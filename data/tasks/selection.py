"""Selection: the best-value set of items under a budget, with requires and excludes."""
from fractions import Fraction

from .common import blocks, check_range, label, layout, number_of

CLASSES = ("requires", "excludes")
NODE_CAP = 300000
ATTEMPTS = 50

RULES_A = [
    "Choose a set of items. Each item has a cost and a value.",
    "The total cost of the chosen items must not be more than the budget.",
    '"X requires Y" means that X may be chosen only if Y is chosen too. Y may be chosen without X.',
    '"X excludes Y" means that X and Y may not both be chosen.',
    "Find the largest total value that a set following all these rules can have.",
]
RULES_B = [
    "Pick any number of the items listed below. Every item has a cost and a value.",
    "The costs of the picked items, added up, may not exceed the budget.",
    'A line "X requires Y" says that picking X is allowed only when Y is picked as well. Y on its own is fine.',
    'A line "X excludes Y" says that X and Y can never be picked together.',
    "Work out the highest total value that a pick obeying every line can reach.",
]
ANSWER = "the largest total value"


def settings(knobs):
    n = knobs["items"]
    out = {
        "items": n,
        "requires": knobs.get("requires", n // 4),
        "excludes": knobs.get("excludes", n // 4),
    }
    check_range("items", n, 6, 60)
    check_range("requires", out["requires"], 0, n)
    check_range("excludes", out["excludes"], 0, n)
    return out


def bits(mask):
    """The positions of the set bits of a whole number."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def solve(inst, drop=()):
    """Largest value and the chosen items; None if the search passes NODE_CAP."""
    items = inst["items"]
    n = len(items)
    # Positions run over the items from best value per cost to worst.
    order = sorted(range(n), key=lambda i: (-Fraction(items[i][1], items[i][0]), i))
    place = {item: pos for pos, item in enumerate(order)}
    cost = [items[i][0] for i in order]
    value = [items[i][1] for i in order]

    needs = [0] * n      # bit set of the positions a position requires directly
    partner = [0] * n    # bit set of the positions a position excludes
    if "requires" not in drop:
        for a, b in inst["requires"]:
            needs[place[a - 1]] |= 1 << place[b - 1]
    if "excludes" not in drop:
        for a, b in inst["excludes"]:
            partner[place[a - 1]] |= 1 << place[b - 1]
            partner[place[b - 1]] |= 1 << place[a - 1]

    # with_[p]: p and everything it requires, through chains.
    with_ = [1 << p for p in range(n)]
    changed = True
    while changed:
        changed = False
        for p in range(n):
            grown = with_[p]
            for q in bits(with_[p]):
                grown |= needs[q] | with_[q]
            if grown != with_[p]:
                with_[p] = grown
                changed = True
    # users[p]: p and everything that requires it, through chains.
    users = [0] * n
    for p in range(n):
        for q in bits(with_[p]):
            users[q] |= 1 << p
    # kills[p]: what can no longer be chosen once p is chosen.
    kills = [0] * n
    for p in range(n):
        for q in bits(with_[p]):
            for r in bits(partner[q]):
                kills[p] |= users[r]

    dead = 0
    for p in range(n):
        if with_[p] & kills[p]:
            dead |= users[p]     # needs two items that exclude each other

    best = [0, 0]                # value, bit set of chosen positions
    nodes = [0]

    def bound(p, cap, val, skip):
        for q in range(p, n):
            if skip >> q & 1:
                continue
            c = cost[q]
            if c > cap:
                return val + value[q] * cap // c
            cap -= c
            val += value[q]
        return val

    def visit(p, cap, val, chosen, gone):
        skip = chosen | gone
        while p < n and skip >> p & 1:
            p += 1
        if val > best[0]:
            best[0], best[1] = val, chosen
        if p == n:
            return
        nodes[0] += 1
        if nodes[0] > NODE_CAP:
            raise OverflowError
        if bound(p, cap, val, skip) <= best[0]:
            return
        # Take p together with what it requires.
        if not with_[p] & gone:
            extra = with_[p] & ~chosen
            c = v = 0
            for q in bits(extra):
                c += cost[q]
                v += value[q]
            if c <= cap:
                visit(p + 1, cap - c, val + v, chosen | extra, gone | kills[p])
        # Leave p out, and with it everything that requires p.
        visit(p + 1, cap, val, chosen, gone | users[p])

    try:
        visit(0, inst["budget"], 0, 0, dead)
    except OverflowError:
        return None
    chosen = sorted(order[p] + 1 for p in range(n) if best[1] >> p & 1)
    return best[0], chosen


def tempting(inst):
    """Best value per cost first, while the item fits and is allowed."""
    items = inst["items"]
    n = len(items)
    needs = {i: set() for i in range(1, n + 1)}
    partner = {i: set() for i in range(1, n + 1)}
    for a, b in inst["requires"]:
        needs[a].add(b)
    for a, b in inst["excludes"]:
        partner[a].add(b)
        partner[b].add(a)
    chosen = set()
    left = inst["budget"]
    while True:
        pick = None
        for i in range(1, n + 1):
            cost, value = items[i - 1]
            if i in chosen or cost > left or needs[i] - chosen or partner[i] & chosen:
                continue
            if pick is None or value * items[pick - 1][0] > items[pick - 1][1] * cost:
                pick = i
        if pick is None:
            break
        chosen.add(pick)
        left -= items[pick - 1][0]
    return sum(items[i - 1][1] for i in chosen)


def reaches(needs, start, goal):
    """True if start requires goal, directly or through a chain."""
    stack, seen = [start], set()
    while stack:
        i = stack.pop()
        if i == goal:
            return True
        if i not in seen:
            seen.add(i)
            stack.extend(needs[i])
    return False


def draw_requires(rng, n, chosen, count):
    """Requires lines; every second one makes an item of the chosen set need an outside item."""
    inside = sorted(chosen)
    outside = [i for i in range(1, n + 1) if i not in chosen]
    needs = {i: [] for i in range(1, n + 1)}
    requires = []
    for _ in range(40 * n):
        if len(requires) == count:
            break
        if len(requires) % 2 == 0 and inside and outside:
            a, b = rng.choice(inside), rng.choice(outside)
        else:
            a, b = rng.between(1, n), rng.between(1, n)
        if a != b and [a, b] not in requires and not reaches(needs, b, a):
            needs[a].append(b)
            requires.append([a, b])
    return sorted(requires)


def draw_excludes(rng, n, chosen, count, requires):
    """Excludes lines; every second one joins two items of the chosen set."""
    inside = sorted(chosen)
    used = {(min(a, b), max(a, b)) for a, b in requires}
    excludes = []
    for _ in range(40 * n):
        if len(excludes) == count:
            break
        if len(excludes) % 2 == 0 and len(inside) >= 2:
            a, b = rng.choice(inside), rng.choice(inside)
        else:
            a, b = rng.between(1, n), rng.between(1, n)
        pair = (min(a, b), max(a, b))
        if a != b and pair not in used:
            used.add(pair)
            excludes.append(list(pair))
    return sorted(excludes)


def generate(rng, knobs):
    """Returns the instance, its answer, the tempting answer and the ablations."""
    k = settings(knobs)
    n = k["items"]
    for _ in range(ATTEMPTS):
        items = []
        for _ in range(n):
            cost = rng.between(12, 80)
            items.append([cost, cost * rng.between(80, 160) // 100 + rng.between(0, 4)])
        budget = sum(cost for cost, _ in items) * rng.between(30, 48) // 100
        inst = {"budget": budget, "items": items, "requires": [], "excludes": []}
        # The requires lines aim at the best free set, the excludes lines at the
        # best set under the requires lines.
        free = solve(inst)
        if free is None:
            continue
        inst["requires"] = draw_requires(rng, n, free[1], k["requires"])
        no_excludes = solve(inst)
        if no_excludes is None:
            continue
        inst["excludes"] = draw_excludes(rng, n, no_excludes[1], k["excludes"], inst["requires"])
        full = solve(inst)
        no_requires = solve(inst, ("requires",))
        if full is None or no_requires is None:
            continue
        parts = {"requires": no_requires[0], "excludes": no_excludes[0]}
        return inst, full[0], tempting(inst), parts
    raise RuntimeError("selection: no instance within the attempt limit")


def render(inst, rng=None):
    """The task text; with rng, the second rendering."""
    rows = [f"{label('I', i)} {c} {v}" for i, (c, v) in enumerate(inst["items"], 1)]
    requires = [f"{label('I', a)} requires {label('I', b)}" for a, b in inst["requires"]]
    excludes = []
    for a, b in inst["excludes"]:
        if rng and rng.below(2):
            a, b = b, a
        excludes.append(f"{label('I', a)} excludes {label('I', b)}")
    if rng:
        rows, requires, excludes = rng.reordered(rows), rng.reordered(requires), rng.reordered(excludes)
    tables = [("Items (name cost value)", rows), ("Requires", requires), ("Excludes", excludes)]
    return layout("selection", RULES_B if rng else RULES_A, [("Budget", inst["budget"])], tables, ANSWER)


def parse(text):
    """The instance described by either rendering."""
    b = blocks(text)
    items = {}
    for row in b["Items"]:
        name, cost, value = row.split()
        items[number_of(name)] = [int(cost), int(value)]
    requires = [[number_of(r.split()[0]), number_of(r.split()[2])] for r in b["Requires"]]
    excludes = [sorted([number_of(r.split()[0]), number_of(r.split()[2])]) for r in b["Excludes"]]
    return {
        "budget": int(b["Budget"]),
        "items": [items[i] for i in range(1, len(items) + 1)],
        "requires": sorted(requires),
        "excludes": sorted(excludes),
    }
