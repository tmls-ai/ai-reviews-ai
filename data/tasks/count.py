"""Count: how many sets of items fit a budget and follow requires and excludes lines."""
from bisect import bisect_right

from .common import blocks, check_range, label, layout, number_of
from .selection import reaches

CLASSES = ("budget", "requires", "excludes")
ATTEMPTS = 200
SHARE = (30, 65)         # the budget keeps about this percentage of the sets the tables allow
TARGET_CAP = 15000       # the budget never aims at more sets than this
ANSWER_CAP = 20000

RULES_A = [
    "A set may hold any of the items below, and the empty set counts as a set. Each item has a cost.",
    "The total cost of the items in the set must not be more than the budget.",
    '"X requires Y" means that X may be in the set only if Y is in it too. Y may be in the set without X.',
    '"X excludes Y" means that X and Y may not both be in the set.',
    "Two sets are different when some item is in one of them and not in the other.",
    "Count the different sets that follow all these rules.",
]
RULES_B = [
    "Form sets out of the items listed below; a set with no item at all is one of them. Every item has a cost.",
    "The costs of the items of a set, added up, may not exceed the budget.",
    'A line "X requires Y" says that a set holding X has to hold Y as well. A set may hold Y without holding X.',
    'A line "X excludes Y" says that no set holds X and Y together.',
    "Sets are the same only if they hold exactly the same items; the order of the items plays no part.",
    "Work out how many different sets obey every line above.",
]
ANSWER = "the number of different sets that follow all these rules"


def settings(knobs):
    n = knobs["items"]
    out = {
        "items": n,
        "requires": knobs.get("requires", n // 4),
        "excludes": knobs.get("excludes", n // 4),
    }
    check_range("items", n, 4, 18)
    check_range("requires", out["requires"], 0, n)
    check_range("excludes", out["excludes"], 0, n)
    return out


def allowed(inst, drop=()):
    """(cost, size) of every set the two tables allow, trying all sets as bit masks."""
    n = len(inst["items"])
    needs = [0] * n      # bit set of the items an item requires directly
    partner = [0] * n    # bit set of the items an item excludes
    if "requires" not in drop:
        for a, b in inst["requires"]:
            needs[a - 1] |= 1 << b - 1
    if "excludes" not in drop:
        for a, b in inst["excludes"]:
            partner[a - 1] |= 1 << b - 1
            partner[b - 1] |= 1 << a - 1
    # One entry per mask; adding item i doubles the tables.
    cost, size, need, ban = [0], [0], [0], [0]
    for i in range(n):
        cost += [x + inst["items"][i] for x in cost]
        size += [x + 1 for x in size]
        need += [x | needs[i] for x in need]
        ban += [x | partner[i] for x in ban]
    return [
        (cost[mask], size[mask]) for mask in range(1 << n)
        if not need[mask] & ~mask and not ban[mask] & mask
    ]


def solve(inst, drop=()):
    """Number of sets that follow the rules, and that number by set size 0..n."""
    by_size = [0] * (len(inst["items"]) + 1)
    for cost, size in allowed(inst, drop):
        if "budget" in drop or cost <= inst["budget"]:
            by_size[size] += 1
    return sum(by_size), by_size


def draw_lines(rng, n, requires_count, excludes_count):
    """Requires lines without a cycle and excludes lines, no pair of items used twice."""
    needs = {i: [] for i in range(1, n + 1)}
    used = set()
    requires, excludes = [], []
    for _ in range(40 * n):
        if len(requires) == requires_count:
            break
        a, b = rng.between(1, n), rng.between(1, n)
        if a != b and (min(a, b), max(a, b)) not in used and not reaches(needs, b, a):
            used.add((min(a, b), max(a, b)))
            needs[a].append(b)
            requires.append([a, b])
    for _ in range(40 * n):
        if len(excludes) == excludes_count:
            break
        a, b = rng.between(1, n), rng.between(1, n)
        if a != b and (min(a, b), max(a, b)) not in used:
            used.add((min(a, b), max(a, b)))
            excludes.append([min(a, b), max(a, b)])
    return sorted(requires), sorted(excludes)


def generate(rng, knobs):
    """Returns the instance, its answer, no tempting answer and the ablations."""
    k = settings(knobs)
    n = k["items"]
    # A class with no line cannot change the answer.
    wanted = 1 + (k["requires"] > 0) + (k["excludes"] > 0)
    best = None
    for _ in range(ATTEMPTS):
        items = [rng.between(12, 80) for _ in range(n)]
        requires, excludes = draw_lines(rng, n, k["requires"], k["excludes"])
        inst = {"budget": 0, "items": items, "requires": requires, "excludes": excludes}
        # The budget is the cost of the set at a drawn place among the allowed sets,
        # cheapest first.
        costs = sorted(cost for cost, _ in allowed(inst))
        target = min(len(costs) * rng.between(*SHARE) // 100, TARGET_CAP)
        inst["budget"] = costs[max(target, 1) - 1]
        answer = bisect_right(costs, inst["budget"])
        parts = {"budget": len(costs)}
        parts.update({c: solve(inst, (c,))[0] for c in ("requires", "excludes")})
        active = sum(parts[c] != answer for c in CLASSES)
        if answer <= ANSWER_CAP and (best is None or active > best[0]):
            best = (active, inst, answer, parts)
        if best is not None and best[0] == wanted:
            break
    if best is None:
        raise RuntimeError("count: no instance within the attempt limit")
    return best[1], best[2], None, best[3]


def render(inst, rng=None):
    """The task text; with rng, the second rendering."""
    rows = [f"{label('I', i)} {cost}" for i, cost in enumerate(inst["items"], 1)]
    requires = [f"{label('I', a)} requires {label('I', b)}" for a, b in inst["requires"]]
    excludes = []
    for a, b in inst["excludes"]:
        if rng and rng.below(2):
            a, b = b, a
        excludes.append(f"{label('I', a)} excludes {label('I', b)}")
    if rng:
        rows, requires, excludes = rng.reordered(rows), rng.reordered(requires), rng.reordered(excludes)
    tables = [("Items (name cost)", rows), ("Requires", requires), ("Excludes", excludes)]
    return layout("count", RULES_B if rng else RULES_A, [("Budget", inst["budget"])], tables, ANSWER)


def parse(text):
    """The instance described by either rendering."""
    b = blocks(text)
    items = {}
    for row in b["Items"]:
        name, cost = row.split()
        items[number_of(name)] = int(cost)
    requires = [[number_of(r.split()[0]), number_of(r.split()[2])] for r in b["Requires"]]
    excludes = [sorted([number_of(r.split()[0]), number_of(r.split()[2])]) for r in b["Excludes"]]
    return {
        "budget": int(b["Budget"]),
        "items": [items[i] for i in range(1, len(items) + 1)],
        "requires": sorted(requires),
        "excludes": sorted(excludes),
    }
