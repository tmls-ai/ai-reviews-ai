"""Paths: how many routes join two places within a road limit and around closed places."""
from .common import blocks, check_range, label, layout, number_of

CLASSES = ("limit", "closed")
ATTEMPTS = 200
ANSWER_CAP = 600         # the answer aimed at is never above this

RULES_A = [
    "Places are joined by roads. Every road can be used in both directions.",
    "A route goes from the start to the goal along roads.",
    "A route never visits a place twice.",
    "A route never visits a closed place.",
    "A route uses at most as many roads as the road limit.",
    "Two routes are different when their sequences of places differ.",
    "Count the different routes that follow all these rules.",
]
RULES_B = [
    "Roads join pairs of places, and a road may be travelled in either direction.",
    "You travel from the start to the goal, moving along one road after another.",
    "No place may appear more than once on a route.",
    "Closed places are out of use: no route passes through any of them.",
    "The number of roads travelled on a route may not exceed the road limit.",
    "Routes count as the same only if they pass through exactly the same places in the same order.",
    "Work out how many different routes obey every line above.",
]
ANSWER = "the number of different routes that follow all these rules"


def settings(knobs):
    out = {"places": knobs["places"]}
    check_range("places", out["places"], 5, 16)
    return out


def solve(inst, drop=()):
    """Number of routes, and that number by roads used (0, 1, 2, ...), by depth-first search."""
    near = {}
    for a, b in inst["roads"]:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    limit = len(near) if "limit" in drop else inst["limit"]
    shut = set() if "closed" in drop else set(inst["closed"])
    by_roads = [0] * len(near)       # a route through all the places uses one road fewer
    on_route = {inst["start"]}

    def walk(place, used):
        if place == inst["goal"]:
            by_roads[used] += 1
            return
        if used == limit:
            return
        for other in near[place]:
            if other not in on_route and other not in shut:
                on_route.add(other)
                walk(other, used + 1)
                on_route.remove(other)

    walk(inst["start"], 0)
    return sum(by_roads), by_roads


def draw_roads(rng, n, wanted):
    """Roads that connect all places: each place joins an earlier one, then drawn pairs."""
    name = rng.shuffled(range(1, n + 1))
    roads = set()
    for i in range(1, n):
        j = rng.below(i)
        roads.add((min(name[i], name[j]), max(name[i], name[j])))
    while len(roads) < wanted:
        a, b = rng.between(1, n), rng.between(1, n)
        if a != b:
            roads.add((min(a, b), max(a, b)))
    return sorted(list(road) for road in roads)


def generate(rng, knobs):
    """Returns the instance, its answer, no tempting answer and the ablations."""
    n = settings(knobs)["places"]
    # The answer aimed at grows with the number of places: 9..54 with 8, 81..486 with 14.
    low = max(2, (n - 5) ** 2)
    high = min(6 * low, ANSWER_CAP)
    best = None
    for _ in range(ATTEMPTS):
        wanted = min(rng.between(n * 7 // 4, n * 5 // 2), n * (n - 1) // 2)
        roads = draw_roads(rng, n, wanted)
        start, goal, *others = rng.shuffled(range(1, n + 1))
        closed = sorted(others[:rng.between(1, n // 4)])
        inst = {"start": start, "goal": goal, "limit": n, "closed": closed, "roads": roads}
        # Routes by roads used, around the closed places and through them; a limit of n
        # holds nothing back. The limit kept is the first one, in a drawn order, that
        # gives an answer in the window and lets both classes change it.
        around = solve(inst)[1]
        through = solve(inst, ("closed",))[1]
        for limit in rng.shuffled(range(1, n - 1)):
            answer = sum(around[:limit + 1])
            parts = {"limit": sum(around), "closed": sum(through[:limit + 1])}
            good = (low <= answer <= high) + sum(parts[c] != answer for c in CLASSES)
            if best is None or good > best[0]:
                best = (good, dict(inst, limit=limit), answer, parts)
        if best[0] == len(CLASSES) + 1:
            break
    return best[1], best[2], None, best[3]


def render(inst, rng=None):
    """The task text; with rng, the second rendering."""
    rows = []
    for a, b in inst["roads"]:
        if rng and rng.below(2):
            a, b = b, a
        rows.append(f"{label('P', a)} {label('P', b)}")
    if rng:
        rows = rng.reordered(rows)
    fields = [
        ("Start", label("P", inst["start"])),
        ("Goal", label("P", inst["goal"])),
        ("Road limit", inst["limit"]),
        ("Closed places", " ".join(label("P", p) for p in inst["closed"])),
    ]
    return layout("paths", RULES_B if rng else RULES_A, fields, [("Roads (place place)", rows)], ANSWER)


def parse(text):
    """The instance described by either rendering."""
    b = blocks(text)
    return {
        "start": number_of(b["Start"]),
        "goal": number_of(b["Goal"]),
        "limit": int(b["Road limit"]),
        "closed": sorted(number_of(name) for name in b["Closed places"].split()),
        "roads": sorted(sorted(number_of(name) for name in row.split()) for row in b["Roads"]),
    }
