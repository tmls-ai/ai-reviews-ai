"""Paths: the routes are counted in rounds, one round for every road used.

After k rounds a table holds, for every set of visited places and every place
in it that a route can stand on, the number of ways to have got there over k
roads. Ways that stand on the goal are counted as routes and not carried on.
"""
from .reader import label, number, row


def parse(fields, tables):
    """Return (start, goal, road limit, closed places, {place: joined places})."""
    start = label(fields["Start"], "P")
    goal = label(fields["Goal"], "P")
    limit = number(fields["Road limit"])
    closed = [label(word, "P") for word in fields["Closed places"].split()]
    joined = {}
    for words in tables["Roads"]:
        a, b = (label(word, "P") for word in row(words, [None, None], "Roads"))
        if a == b or b in joined.get(a, ()):
            raise ValueError(f"bad or repeated road {' '.join(words)!r}")
        joined.setdefault(a, set()).add(b)
        joined.setdefault(b, set()).add(a)
    if sorted(joined) != list(range(1, len(joined) + 1)):
        raise ValueError("the places in the Roads table are not P01, P02, ... without a gap")
    if start == goal or start not in joined or goal not in joined:
        raise ValueError("start and goal are not two places of the Roads table")
    if not closed or closed != sorted(set(closed)):
        raise ValueError("the closed places are not one or more labels in number order")
    if any(place in (start, goal) or place not in joined for place in closed):
        raise ValueError("a closed place is the start, the goal or not in the Roads table")
    reached = {start}
    edge = [start]
    while edge:
        edge = [there for here in edge for there in joined[here] if there not in reached]
        reached.update(edge)
    if len(reached) != len(joined):
        raise ValueError("the roads do not connect all the places")
    return start, goal, limit, closed, joined


def routes_by_roads(start, goal, limit, closed, joined):
    """The number of routes for every number of roads used, from 0 roads up to
    one fewer than the places. limit=None drops the road limit."""
    most = len(joined) - 1
    if limit is not None:
        most = min(most, limit)
    counts = [0] * len(joined)
    # (visited places as bits, place stood on) -> number of ways
    table = {(1 << start, start): 1}
    for used in range(most + 1):
        after = {}
        for (seen, here), ways in table.items():
            if here == goal:
                counts[used] += ways
            elif used < most:
                for there in joined[here]:
                    if there not in closed and not seen >> there & 1:
                        state = (seen | 1 << there, there)
                        after[state] = after.get(state, 0) + ways
        table = after
    return counts


def solve(fields, tables):
    return sum(routes_by_roads(*parse(fields, tables)))
