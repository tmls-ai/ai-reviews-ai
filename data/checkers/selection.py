"""Selection: decide the items one by one, in or out.

Each decision rules out the items it makes impossible. A branch is dropped
when an upper bound on what it can still reach does not beat the best set
found so far. The main bound comes from a cost table over shifted values,
see solve.
"""
from fractions import Fraction

from .reader import label, number, row


def parse(fields, tables):
    budget = number(fields["Budget"])
    cost = {}
    value = {}
    for words in tables["Items"]:
        name, c, v = row(words, [None, None, None], "Items")
        item = label(name, "I")
        if item in cost:
            raise ValueError(f"item {name} listed twice")
        cost[item] = number(c)
        value[item] = number(v)
    requires = []
    for words in tables["Requires"]:
        x, _, y = row(words, [None, "requires", None], "Requires")
        requires.append((label(x, "I"), label(y, "I")))
    excludes = []
    for words in tables["Excludes"]:
        x, _, y = row(words, [None, "excludes", None], "Excludes")
        excludes.append((label(x, "I"), label(y, "I")))
    for x, y in requires + excludes:
        if x not in cost or y not in cost or x == y:
            raise ValueError(f"bad pair I{x:02d} I{y:02d}")
    return budget, cost, value, requires, excludes


# Step sizes of the rounds that improve the shifted values.
STEPS = [4] * 10 + [2] * 15 + [1] * 25


def rate(item, cost, value):
    """Value per cost, exact."""
    if cost[item] == 0:
        return Fraction(10 ** 9)
    return Fraction(value[item], cost[item])


def decision_order(cost, value, requires, early):
    """Items so that every item comes after the items it requires.

    Among the items that may come next, those in early go first, then the
    best value per cost.
    """
    needs = {item: set() for item in cost}
    for x, y in requires:
        needs[x].add(y)
    order = []
    placed = set()
    left = set(cost)
    while left:
        ready = [item for item in left if needs[item] <= placed]
        if not ready:
            raise ValueError("the requirements form a cycle")
        nxt = min(ready, key=lambda item: (item not in early, -rate(item, cost, value), item))
        order.append(nxt)
        placed.add(nxt)
        left.remove(nxt)
    return order


def going_rate(budget, cost, value):
    """Value per cost of the first item that does not fit when the items are
    taken best rate first with both tables ignored."""
    left = budget
    for item in sorted(cost, key=lambda item: (-rate(item, cost, value), item)):
        if cost[item] > left:
            return rate(item, cost, value)
        left -= cost[item]
    return Fraction(0)


def first_amounts(budget, cost, value, requires, excludes):
    """Starting amounts for the shifted values, one per table line.

    An item worth more than the going rate pays for a poor item it requires,
    or for the item it excludes.
    """
    going = going_rate(budget, cost, value)
    gain = {item: value[item] - going * cost[item] for item in cost}
    pulls = {}
    for x, y in requires:
        amount = max(0, int(min(gain[x], -gain[y])))
        gain[x] -= amount
        gain[y] += amount
        pulls[(x, y)] = amount
    clashes = {}
    for a, b in excludes:
        amount = max(0, int(min(gain[a], gain[b])))
        gain[a] -= amount
        gain[b] -= amount
        clashes[(a, b)] = amount
    return pulls, clashes


def shift(value, pulls, clashes):
    """The shifted values and the amount counted up front."""
    shifted = dict(value)
    for (x, y), amount in pulls.items():
        shifted[x] -= amount
        shifted[y] += amount
    for (a, b), amount in clashes.items():
        shifted[a] -= amount
        shifted[b] -= amount
    return shifted, sum(clashes.values())


def room_table(order, cost, worth, budget):
    """room[i][c]: most worth from order[i:] within cost c, both tables ignored."""
    room = [None] * len(order) + [[0] * (budget + 1)]
    for i in range(len(order) - 1, -1, -1):
        c, v = cost[order[i]], worth[order[i]]
        below = room[i + 1]
        if v <= 0 or c > budget:
            room[i] = below
        else:
            room[i] = below[:c] + [
                skip if skip >= take + v else take + v
                for skip, take in zip(below[c:], below)
            ]
    return room


def table_pick(order, cost, room, budget):
    """One set of items that reaches room[0][budget]."""
    picked = set()
    left = budget
    for i, item in enumerate(order):
        if room[i][left] != room[i + 1][left]:
            picked.add(item)
            left -= cost[item]
    return picked


def solve(fields, tables):
    budget, cost, value, requires, excludes = parse(fields, tables)
    requires = sorted(set(requires))
    excludes = sorted({(min(pair), max(pair)) for pair in excludes})

    # The main bound works on shifted values. For a line "x requires y" an
    # amount may be moved from the value of x to the value of y: an allowed
    # set never has x without y, so its total does not drop. For a line
    # "a excludes b" an amount may be taken off both values and counted once
    # up front: an allowed set has at most one of the two. With any amounts
    # of zero or more, no allowed set is worth more than the amounts counted
    # up front plus the best total of shifted values within the budget.
    pulls, clashes = first_amounts(budget, cost, value, requires, excludes)

    # Items in a line with an amount are decided first: once they are settled
    # the bound has little slack left.
    early = set()
    for pair, amount in list(pulls.items()) + list(clashes.items()):
        if amount:
            early.update(pair)
    order = decision_order(cost, value, requires, early)
    place = {item: i for i, item in enumerate(order)}
    n = len(order)

    # Improve the amounts. Each round takes the best set for the shifted
    # values with both tables ignored and moves every amount one step against
    # the way that set treats its line. The lowest bound seen is kept.
    kept = None
    for step in STEPS:
        shifted, front = shift(value, pulls, clashes)
        room = room_table(order, cost, shifted, budget)
        if kept is None or front + room[0][budget] < kept[0]:
            kept = (front + room[0][budget], dict(pulls), dict(clashes), room)
        picked = table_pick(order, cost, room, budget)
        moved = False
        for (x, y), amount in pulls.items():
            new = max(0, amount - step * ((y in picked) - (x in picked)))
            moved = moved or new != amount
            pulls[(x, y)] = new
        for (a, b), amount in clashes.items():
            new = max(0, amount - step * (1 - (a in picked) - (b in picked)))
            moved = moved or new != amount
            clashes[(a, b)] = new
        if not moved:
            break
    _, pulls, clashes, room = kept
    pulls = [(x, y, amount) for (x, y), amount in pulls.items() if amount]
    # the item of a pair that is decided first is named first
    clashes = [
        (a, b, amount) if place[a] < place[b] else (b, a, amount)
        for (a, b), amount in clashes.items() if amount
    ]

    partners = {item: [] for item in cost}   # may not be chosen together
    for x, y in excludes:
        partners[x].append(y)
        partners[y].append(x)
    dependents = {item: [] for item in cost}  # items that require this one
    for x, y in requires:
        dependents[y].append(x)
    # fall[item]: the item and everything that requires it, directly or not.
    fall = {}
    for item in reversed(order):
        fall[item] = {item}
        for other in dependents[item]:
            fall[item] |= fall[other]
    # Ruled out when an item goes in: its partners and all that falls with
    # them. Ruled out when an item stays out: all that falls with it.
    out_if_in = {
        item: [other for partner in partners[item] for other in sorted(fall[partner])]
        for item in cost
    }
    out_if_out = {item: sorted(fall[item] - {item}) for item in cost}

    # blocked[item] counts the decisions made so far that rule the item out.
    blocked = {item: 0 for item in cost}
    chosen = set()
    best = 0

    def ceiling(i, left, total):
        """No allowed set that keeps the decisions on order[:i] is worth more.

        Only the lines with an item still to decide are shifted here; for the
        decided items the real values are in total.
        """
        extra = 0
        for x, y, amount in pulls:
            # y is decided, x is not: y holds value that belongs to x
            if place[y] < i <= place[x] and y in chosen:
                extra += amount
        for a, b, amount in clashes:
            # b is not decided, and a is not decided or is left out
            if i <= place[b] and (i <= place[a] or a not in chosen):
                extra += amount
        return total + extra + room[i][left]

    def search(i, left, total):
        """Decide order[i:], with total the value of the chosen items so far."""
        nonlocal best
        if total > best:
            best = total
        if i == n or ceiling(i, left, total) <= best:
            return
        # second bound: the items not ruled out cannot add more than all
        # their values
        if total + sum(value[other] for other in order[i:] if not blocked[other]) <= best:
            return
        item = order[i]
        if blocked[item] == 0 and cost[item] <= left:
            chosen.add(item)
            for other in out_if_in[item]:
                blocked[other] += 1
            search(i + 1, left - cost[item], total + value[item])
            for other in out_if_in[item]:
                blocked[other] -= 1
            chosen.remove(item)
        for other in out_if_out[item]:
            blocked[other] += 1
        search(i + 1, left, total)
        for other in out_if_out[item]:
            blocked[other] -= 1

    search(0, budget, 0)
    return best
