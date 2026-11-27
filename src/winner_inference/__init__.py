"""Conditional inference for a Gaussian coordinate selected by its maximum."""
from .core import (Interval, conditional_pivot, selective_interval, naive_interval,
                   select_winner, null_naive_coverage)

__all__ = ["Interval", "conditional_pivot", "selective_interval", "naive_interval",
           "select_winner", "null_naive_coverage"]
