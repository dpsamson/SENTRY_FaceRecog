"""Synthetic UUID mapping shared by tests and mocks (from the system overview).

These are invented fixture IDs. They never replace official backend UUIDs and a
synthetic template UUID is not evidence of enrollment.
"""
from __future__ import annotations


def _uuid(prefix: str, n: int) -> str:
    if not 1 <= n <= 999_999_999_999:
        raise ValueError("n out of range")
    return f"{prefix}-0000-4000-8000-{n:012d}"


def user_uuid(n: int) -> str:
    """U001..U007 -> 10000000-0000-4000-8000-00000000000N"""
    return _uuid("10000000", n)


def vehicle_uuid(n: int) -> str:
    return _uuid("20000000", n)


def template_uuid(n: int) -> str:
    return _uuid("11000000", n)


def correlation_uuid(n: int) -> str:
    return _uuid("70000000", n)


def event_uuid(n: int) -> str:
    return _uuid("80000000", n)
