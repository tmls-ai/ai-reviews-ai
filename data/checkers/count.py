"""Count: decide the items one by one, in or out, and count the finished choices.

An item is decided after every item it requires, so it is known at once
whether it may go in. Only allowed choices are followed, so every finished
choice is one counted set. A branch is finished early when none of the items
still to decide fits in the budget that is left.
"""
from .reader import label, number, row


def parse(fields, tables):
    budget = number(fields["Budget"])
    cost = {}
    for words in tables["Items"]:
        name, c = row(words, [None, None], "Items")
        item = label(name, "I")
        if item in cost:
            raise ValueError(f"item {name} listed twice")
        cost[item] = number(c)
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
    return budget, cost, requires, excludes


def decision_order(cost, needs):
    """Items so that every item comes after the items it requires."""
    order = []
    placed = set()
    left = sorted(cost)
    while left:
        ready = [item for item in left if needs[item] <= placed]
        if not ready:
            raise ValueError("the requirements form a cycle")
        order.append(ready[0])
        placed.add(ready[0])
        left.remove(ready[0])
    return order


def sets_by_size(budget, cost, requires, excludes):
    """The number of allowed sets of each size, from 0 to the number of items."""
    needs = {item: set() for item in cost}
    for x, y in requires:
        needs[x].add(y)
    clashes = {item: set() for item in cost}
    for x, y in excludes:
        clashes[x].add(y)
        clashes[y].add(x)
    order = decision_order(cost, needs)
    # cheapest[k]: the lowest cost among the items decided at step k or later
    cheapest = [0] * len(order)
    for k in reversed(range(len(order))):
        cheapest[k] = cost[order[k]]
        if k + 1 < len(order):
            cheapest[k] = min(cheapest[k], cheapest[k + 1])
    counts = [0] * (len(order) + 1)
    chosen = set()

    def decide(k, left):
        if k == len(order) or cheapest[k] > left:
            # every item still to decide stays out
            counts[len(chosen)] += 1
            return
        item = order[k]
        decide(k + 1, left)
        if cost[item] <= left and needs[item] <= chosen and not clashes[item] & chosen:
            chosen.add(item)
            decide(k + 1, left - cost[item])
            chosen.remove(item)

    decide(0, budget)
    return counts


def solve(fields, tables):
    return sum(sets_by_size(*parse(fields, tables)))
