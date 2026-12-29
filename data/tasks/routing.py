"""Routing: the cheapest route with a required stop and a limit on toll uses."""
import heapq

from .common import blocks, check_range, label, layout, number_of

CLASSES = ("toll_cap", "stop")
ATTEMPTS = 30

RULES_A = [
    "Places are joined by roads. Every road can be used in both directions and costs the same either way.",
    "A route goes from the start to the goal along roads. Places and roads may be used more than once.",
    "The route must pass through the required stop at least once.",
    "Roads of kind toll are toll roads. Each use of a toll road counts as one toll use, also when the same road is used again, and the route may have at most as many toll uses as the toll limit.",
    "The cost of a route is the sum of the costs of the roads it uses, counting a road every time it is used.",
    "Find the lowest cost of a route that follows these rules.",
]
RULES_B = [
    "Roads join pairs of places. A road may be travelled in either direction at the same cost.",
    "You travel from the start to the goal along roads. Visiting a place more than once and travelling a road more than once are both allowed.",
    "Somewhere on the way the route has to pass through the required stop.",
    "A road of kind toll is a toll road. Every time a toll road is travelled counts as one toll use, repeats included, and the toll uses of the whole route may not exceed the toll limit.",
    "A route costs the sum of its road costs, with a road counted each time it is travelled.",
    "Work out the smallest cost such a route can have.",
]
ANSWER = "the lowest route cost"


def settings(knobs):
    n = knobs["places"]
    out = {
        "places": n,
        "toll_cap": knobs["toll_cap"],
        "free_roads": knobs.get("free_roads", n * 3 // 2),
        "toll_roads": knobs.get("toll_roads", n * 4 // 5),
    }
    check_range("places", n, 6, 40)
    check_range("toll_cap", out["toll_cap"], 0, 9)
    check_range("free_roads", out["free_roads"], n - 1, n * n)
    check_range("toll_roads", out["toll_roads"], 0, n * n)
    return out


def solve(inst, drop=()):
    """Lowest cost and the route as a list of places; None if there is no route."""
    cap = None if "toll_cap" in drop else inst["toll_cap"]
    stop = None if "stop" in drop else inst["stop"]
    near = {}
    for a, b, cost, toll in inst["roads"]:
        near.setdefault(a, []).append((b, cost, toll))
        near.setdefault(b, []).append((a, cost, toll))
    # A state is (place, toll uses so far, stop visited).
    first = (inst["start"], 0, stop is None or inst["start"] == stop)
    best = {first: 0}
    back = {}
    heap = [(0, first)]
    while heap:
        cost, state = heapq.heappop(heap)
        if cost > best[state]:
            continue
        place, tolls, seen = state
        if place == inst["goal"] and seen:
            route = [place]
            while state in back:
                state = back[state]
                route.append(state[0])
            return cost, route[::-1]
        for other, step, toll in near.get(place, []):
            used = tolls + toll if cap is not None else 0
            if cap is not None and used > cap:
                continue
            nxt = (other, used, seen or other == stop)
            if cost + step < best.get(nxt, cost + step + 1):
                best[nxt] = cost + step
                back[nxt] = state
                heapq.heappush(heap, (cost + step, nxt))
    return None


def tempting(inst):
    """The cheapest route through the stop when the toll limit is ignored."""
    return solve(inst, ("toll_cap",))[0]


def draw_roads(rng, k):
    """Roads between places on a hidden line; place numbers are shuffled."""
    n = k["places"]
    name = rng.shuffled(range(1, n + 1))     # name[position on the line]
    roads = {}
    count = [0, 0]                           # free roads, toll roads

    def add(a, b, toll):
        gap = b - a
        if toll:
            cost = gap * rng.between(2, 4) + rng.between(1, 6)
        else:
            cost = gap * rng.between(7, 12) + rng.between(0, 9)
        roads[(a, b)] = [cost, toll]
        count[toll] += 1

    # A free road back from every position keeps all places connected.
    for b in range(1, n):
        add(b - rng.between(1, min(3, b)), b, 0)
    for toll, wanted, low, high in ((0, k["free_roads"], 1, 4), (1, k["toll_roads"], 2, 6)):
        for _ in range(40 * n):
            if count[toll] >= wanted:
                break
            a = rng.below(n)
            b = a + rng.between(low, high)
            if b < n and (a, b) not in roads:
                add(a, b, toll)
    out = []
    for (a, b), (cost, toll) in roads.items():
        out.append([min(name[a], name[b]), max(name[a], name[b]), cost, toll])
    return name, sorted(out)


def generate(rng, knobs):
    """Returns the instance, its answer, the tempting answer and the ablations."""
    k = settings(knobs)
    n = k["places"]
    for _ in range(ATTEMPTS):
        name, roads = draw_roads(rng, k)
        inst = {"start": name[0], "goal": name[n - 1], "stop": None,
                "toll_cap": k["toll_cap"], "roads": roads}
        # Take the first stop for which both the toll limit and the stop matter.
        for position in rng.shuffled(range(1, n - 1)):
            inst["stop"] = name[position]
            answer = solve(inst)[0]
            parts = {c: solve(inst, (c,))[0] for c in CLASSES}
            if answer not in parts.values():
                return inst, answer, parts["toll_cap"], parts
    # No draw had such a stop: the last one is kept.
    return inst, answer, parts["toll_cap"], parts


def render(inst, rng=None):
    """The task text; with rng, the second rendering."""
    rows = []
    for a, b, cost, toll in inst["roads"]:
        if rng and rng.below(2):
            a, b = b, a
        rows.append(f"{label('P', a)} {label('P', b)} {cost} {'toll' if toll else 'free'}")
    if rng:
        rows = rng.reordered(rows)
    fields = [
        ("Start", label("P", inst["start"])),
        ("Goal", label("P", inst["goal"])),
        ("Required stop", label("P", inst["stop"])),
        ("Toll limit", inst["toll_cap"]),
    ]
    tables = [("Roads (place place cost kind)", rows)]
    return layout("routing", RULES_B if rng else RULES_A, fields, tables, ANSWER)


def parse(text):
    """The instance described by either rendering."""
    b = blocks(text)
    roads = []
    for row in b["Roads"]:
        a, c, cost, kind = row.split()
        roads.append(sorted([number_of(a), number_of(c)]) + [int(cost), int(kind == "toll")])
    return {
        "start": number_of(b["Start"]),
        "goal": number_of(b["Goal"]),
        "stop": number_of(b["Required stop"]),
        "toll_cap": int(b["Toll limit"]),
        "roads": sorted(roads),
    }
