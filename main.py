"""Fastest Python factorer for up to 128 integers below 2^62.

Pipeline: one primorial gcd strips every prime factor up to 1000,
deterministic Miller-Rabin (the known 7-base set for < 2^64) settles
primes, squares are split with isqrt, and the remaining hard composites
are factored together by a batched Pollard-Brent search: one polynomial
sequence run modulo the product of all hard numbers advances every
number's rho walk at once (reduction mod each factor is exact), so a
single Python loop does the work of many. Anything the batch cannot
split falls back to a plain per-number Brent search.
"""
import os
import sys
from math import gcd, isqrt


def _primes_upto(n):
    bs = bytearray(b"\x01") * (n + 1)
    bs[0:2] = b"\x00\x00"
    for i in range(2, isqrt(n) + 1):
        if bs[i]:
            bs[i * i::i] = b"\x00" * len(bs[i * i::i])
    return [i for i in range(n + 1) if bs[i]]


_SMALL = _primes_upto(1000)
_PRIMORIAL = 1
for _p in _SMALL:
    _PRIMORIAL *= _p

# Deterministic for n < 2^64.
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _brent_one(n):
    """One proper factor of composite n, plain Brent cycle search."""
    if n % 2 == 0:
        return 2
    c = 1
    while True:
        y, r, q, g = 2, 1, 1, 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(128, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
            if r > 1 << 22:
                break
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if 1 < g < n:
            return g
        c += 1


def _batch_split(hard):
    """Split as many of `hard` (composites) as one batched rho run can.

    Returns {n: proper_factor}. The walk runs modulo M = product(hard);
    a gcd hit is then attributed to individual numbers, with a
    step-by-step backtrack over the last batch when a hit swallows a
    whole number. Numbers already split leave M so they cannot keep
    retriggering the gcd.
    """
    remaining = list(hard)
    found = {}
    if not remaining:
        return found
    M = 1
    for n in remaining:
        M *= n
    c = 1
    y, r, q = 2, 1, 1
    steps = 0
    while remaining and steps < 900_000:
        x = y
        for _ in range(r):
            y = (y * y + c) % M
        steps += r
        k = 0
        while k < r and remaining:
            ys = y
            batch = min(96, r - k)
            for _ in range(batch):
                y = (y * y + c) % M
                q = q * (x - y) % M
            steps += batch
            g = gcd(q, M)
            if g > 1:
                newly = []
                for n in remaining:
                    d = gcd(g, n)
                    if 1 < d < n:
                        found[n] = d
                        newly.append(n)
                if len(newly) < len(remaining) and (g == M or any(gcd(g, n) == n for n in remaining if n not in found)):
                    # Backtrack this batch one step at a time.
                    yy = ys
                    for _ in range(batch):
                        yy = (yy * yy + c) % M
                        for n in remaining:
                            if n in found:
                                continue
                            d = gcd((x - yy) % n, n)
                            if 1 < d < n:
                                found[n] = d
                                newly.append(n)
                if newly:
                    remaining = [n for n in remaining if n not in found]
                    if not remaining:
                        break
                    M = 1
                    for n in remaining:
                        M *= n
                    y %= M
                    x %= M
                    q = 1
                else:
                    # The walk cycled modulo a whole remaining number
                    # (a difference hit 0) without splitting it; q would
                    # retrigger this same hit every batch. Restart the
                    # remaining numbers on a fresh polynomial instead.
                    c += 1
                    y, r, q = 2, 1, 1
                    break
            k += batch
        else:
            r <<= 1
            continue
        continue
    return found


def _strip_small(n, out):
    """Move every prime factor <= 1000 of n into out; return the rest."""
    g = gcd(n, _PRIMORIAL)
    if g > 1:
        for p in _SMALL:
            if p * p > g:
                break
            while g % p == 0:
                out.append(p)
                n //= p
                g //= p
            if g == 1:
                break
        if g > 1:  # g itself is prime (<= 1000) and divides n
            while n % g == 0:
                out.append(g)
                n //= g
    return n


def solve(numbers):
    # Dedupe, strip small factors, then classify every remainder so all
    # hard composites from the whole test share one batched rho run.
    uniq = list(dict.fromkeys(numbers))
    facs = {n: [] for n in uniq}
    stack = []  # (root, m) still to classify
    for n in uniq:
        m = _strip_small(n, facs[n])
        if m > 1:
            stack.append((n, m))
    hard = []  # (root, composite)
    while stack or hard:
        while stack:
            root, m = stack.pop()
            if m == 1:
                continue
            s = isqrt(m)
            if s * s == m:
                stack.append((root, s))
                stack.append((root, s))
            elif is_prime(m):
                facs[root].append(m)
            else:
                hard.append((root, m))
        if not hard:
            break
        # Groups of four: the packed modulus stays near 248 bits, where
        # big-int multiplication in C beats four separate Python walks;
        # larger groups measured slower, a lone number goes singly.
        for i in range(0, len(hard), 4):
            group = hard[i:i + 4]
            if len(group) == 1:
                root, m = group[0]
                d = _brent_one(m)
                stack.append((root, d))
                stack.append((root, m // d))
            else:
                splits = _batch_split([m for _, m in group])
                for root, m in group:
                    d = splits.get(m)
                    if not d:  # batch gave up on this one; do it singly
                        d = _brent_one(m)
                    stack.append((root, d))
                    stack.append((root, m // d))
        hard = []
    lines = []
    for n in numbers:
        f = facs[n]
        f.sort()
        lines.append(" ".join(map(str, f)))
    return "\n".join(lines) + "\n"


def main():
    in_dir = "/input"
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read().split()
        numbers = list(map(int, data[1:1 + int(data[0])]))
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
            fh.write(solve(numbers))
    else:  # local check: stdin -> stdout
        data = sys.stdin.buffer.read().split()
        if data:
            numbers = list(map(int, data[1:1 + int(data[0])]))
            sys.stdout.write(solve(numbers))


if __name__ == "__main__":
    main()
