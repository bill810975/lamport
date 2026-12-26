"""Separate the cap and position contrasts. No cross-run resampling."""

import statistics

from design import ORDERS, finite


def peak(intervals):
    """Largest number of overlapping [first visible text, HTTP end) intervals."""
    events = []
    for first, end in intervals:
        if not finite(first) or not finite(end) or not 0 <= first < end:
            raise ValueError("bad streaming interval")
        events.extend(((first, 1), (end, -1)))
    active = high = 0
    # Sorting by delta breaks exact ties with departures before arrivals.
    for _, delta in sorted(events):
        active += delta
        high = max(high, active)
    return high


def summarize(rows):
    """Each row is (1-based pair number, chronological order, D rate, P rate)."""
    effects, positions = [], []
    for i, (row, expected) in enumerate(zip(rows, ORDERS, strict=True), 1):
        index, order, default, plan = row
        if type(index) is not int or index != i or order != expected:
            raise ValueError("wrong restart sequence")
        if any(not finite(rate) or rate <= 0 for rate in (default, plan)):
            raise ValueError("invalid throughput")
        effects.append(plan / default)
        positions.append(plan / default if order == "DP" else default / plan)
    return {
        "plan_ratio": statistics.geometric_mean(effects),
        "second_ratio": statistics.geometric_mean(positions),
        "range": [min(effects), max(effects)],
        "plan_faster": sum(x > 1 for x in effects),
    }
