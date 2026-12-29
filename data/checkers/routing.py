"""Routing: two legs, each relaxed layer by layer over the toll uses."""
from .reader import label, number, row

FAR = float("inf")


def parse(fields, tables):
    start = label(fields["Start"], "P")
    goal = label(fields["Goal"], "P")
    stop = label(fields["Required stop"], "P")
    cap = number(fields["Toll limit"])
    free = []
    toll = []
    seen = set()
    for words in tables["Roads"]:
        a, b, c, kind = row(words, [None, None, None, None], "Roads")
        a, b, c = label(a, "P"), label(b, "P"), number(c)
        pair = (min(a, b), max(a, b))
        if a == b or pair in seen or c < 1:
            raise ValueError(f"bad road {' '.join(words)!r}")
        seen.add(pair)
        if kind == "free":
            free.append((a, b, c))
        elif kind == "toll":
            toll.append((a, b, c))
        else:
            raise ValueError(f"unknown road kind {kind!r}")
    return start, goal, stop, cap, free, toll


def relax(dist, roads):
    """Lower the costs along the given roads until nothing changes."""
    changed = True
    while changed:
        changed = False
        for a, b, c in roads:
            if dist[a] + c < dist[b]:
                dist[b] = dist[a] + c
                changed = True
            if dist[b] + c < dist[a]:
                dist[a] = dist[b] + c
                changed = True


def layers(source, places, free, toll, cap):
    """List over k = 0..cap of {place: lowest cost from source with at most k toll uses}."""
    dist = {place: FAR for place in places}
    dist[source] = 0
    relax(dist, free)
    out = [dist]
    for _ in range(cap):
        # one more toll use: a single toll road taken from the layer before
        more = dict(dist)
        for a, b, c in toll:
            if dist[a] + c < more[b]:
                more[b] = dist[a] + c
            if dist[b] + c < more[a]:
                more[a] = dist[b] + c
        relax(more, free)
        out.append(more)
        dist = more
    return out


def solve(fields, tables):
    start, goal, stop, cap, free, toll = parse(fields, tables)
    places = {start, goal, stop}
    for a, b, _ in free + toll:
        places.add(a)
        places.add(b)
    # A route is a leg from the start to the stop followed by a leg from the
    # stop to the goal; the two legs share the toll limit.
    first = layers(start, places, free, toll, cap)
    second = layers(stop, places, free, toll, cap)
    best = min(first[k][stop] + second[cap - k][goal] for k in range(cap + 1))
    if best == FAR:
        raise ValueError("no route")
    return best
