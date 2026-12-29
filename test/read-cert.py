#!/usr/bin/env python3
"""Checks that to_binary_slow in zmij.cc can decide ties without a bigint.

read multiplies a significand 1 <= w < 2**64 by P = floor(10**q * 2**(127 - b)),
b = floor(log2(10**q)), for q in [-342, 308]. At that scale every midpoint
between doubles is a multiple of 2**137. For each q this counts the w for which
w * P is within [-2**64, 2**64) of such a multiple, so that floor(w * P / 2**64)
is on it or one below, and checks that w * 10**q * 2**(127 - b) is then exactly
the multiple: there, the value is a tie.
"""
from math import gcd

B, N = 1 << 64, 1 << 137


def power(q):
    """Returns 10**q * 2**(127 - b) as a reduced fraction."""
    a, d = 10**max(q, 0), 10**max(-q, 0)
    shift = 127 + d.bit_length() - a.bit_length() + (q < 0)
    a <<= max(shift, 0)
    d <<= max(-shift, 0)
    assert d << 127 <= a < d << 128
    g = gcd(a, d)
    return a // g, d // g


def floor_sum(n, m, a, b):
    """Returns the sum of floor((a * i + b) / m) for 0 <= i < n."""
    total = 0
    while True:
        u, a = divmod(a, m)
        v, b = divmod(b, m)
        total += u * n * (n - 1) // 2 + v * n
        n, b = divmod(a * n + b, m)
        if n == 0:
            return total
        a, m = m, a


def count_near(f, n):
    """Counts 1 <= w <= n and k with -B <= w * f - k * N < B."""
    return floor_sum(n, N, f, f + B) - floor_sum(n, N, f, f - B)


for q in range(-342, 309):
    a, d = power(q)
    # w * a / d is a multiple of N exactly when w is a multiple of `period`.
    period = N * d // gcd(a, N * d)
    false_ties = count_near(a // d, B - 1) - (B - 1) // period
    assert false_ties == 0, (q, false_ties)
print('no false ties for q in [-342, 308]')
