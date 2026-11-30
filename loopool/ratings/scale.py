"""From a rating to the number a screen shows. Today the displayed number is the rating, rounded.

This is the one place a different scale (a FargoRate-like mapping, for instance) would go: ratings are kept and compared
on the Glicko-2 scale everywhere else, and only turned into a display number here.
"""

from __future__ import annotations

import math


def display(rating: float) -> int:
    """The number to show for a rating: rounded, halves up (as the old UI rounded)."""
    return math.floor(rating + 0.5)
