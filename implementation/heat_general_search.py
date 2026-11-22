"""Budgeted time-partition selection with local Binev costs and shared traces."""

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Path:
    score: object
    choices: tuple


def best_path(catalog, budget, grading, *, start, end, interface_cost, initial_cost):
    """Minimize the sum of squared slab and interface costs on a graded tiling.

    The catalog maps aligned time intervals to (positive charge, cost) pairs.
    Costs may be exact fractions or floating-point values. Return None when
    there is no feasible path. Ties prefer lower total charge, followed by a
    fixed reverse order of the intervals and charges. The interface cost is
    charged only between adjacent selected intervals.
    """
    if not isinstance(budget, int) or budget < 0 or grading <= 0 or start >= end:
        raise ValueError("Invalid budget, grading, or time horizon")
    ending = defaultdict(list)
    states = {}
    parents = {}
    intervals = sorted(catalog, key=lambda i: (i[1], i[0]))
    for interval in intervals:
        left, right = interval
        if not start <= left < right <= end:
            raise ValueError("Interval is outside the time horizon")
        menu = sorted(catalog[interval])
        for charge, cost in menu:
            if not isinstance(charge, int) or charge < 1 or not cost >= 0:
                raise ValueError("Expected positive integer charges and nonnegative costs")
        previous = []
        if left == start:
            previous.append((None, {0: 0}, initial_cost(interval)))
        else:
            for source in ending[left]:
                if right - left <= grading * (left - source[0]):
                    previous.append((source, states[source], interface_cost(source, interval)))
        scores = {}
        traces = {}
        for source, source_states, jump in previous:
            if not jump >= 0:
                raise ValueError("Interface costs must be nonnegative")
            for charge, cost in menu:
                for used, score in source_states.items():
                    total = used + charge
                    if total > budget:
                        continue
                    candidate = score + jump + cost
                    if total not in scores or candidate < scores[total]:
                        scores[total] = candidate
                        traces[total] = (source, used, charge)
        if scores:
            states[interval] = scores
            parents[interval] = traces
            ending[right].append(interval)
    winner = min(((score, used, interval) for interval in ending[end]
                  for used, score in states[interval].items()), default=None)
    if winner is None:
        return None
    score, used, interval = winner
    choices = []
    while interval is not None:
        source, used, charge = parents[interval][used]
        choices.append((interval, charge))
        interval = source
    return Path(score, tuple(reversed(choices)))
