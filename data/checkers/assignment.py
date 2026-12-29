"""Assignment: search over permutations, one worker at a time.

A branch is dropped when a lower bound on its total cost does not beat the
best complete assignment found so far.
"""
from .reader import label, number, row


def parse(fields, tables):
    rows = tables["Costs"]
    jobs = [label(word, "J") for word in rows[0]]
    cost = {}
    for words in rows[1:]:
        if len(words) != len(jobs) + 1:
            raise ValueError("a cost row has the wrong number of columns")
        worker = label(words[0], "W")
        if worker in cost:
            raise ValueError(f"worker {words[0]} listed twice")
        cost[worker] = {job: number(word) for job, word in zip(jobs, words[1:])}
    if len(set(jobs)) != len(jobs) or len(cost) != len(jobs):
        raise ValueError("the cost table is not square")
    forbidden = set()
    for words in tables["Forbidden"]:
        w, j = row(words, [None, None], "Forbidden")
        pair = (label(w, "W"), label(j, "J"))
        if pair[0] not in cost or pair[1] not in jobs:
            raise ValueError(f"unknown pair {w} {j}")
        forbidden.add(pair)
    return sorted(cost), sorted(jobs), cost, forbidden


def solve(fields, tables):
    workers, jobs, cost, forbidden = parse(fields, tables)

    # Allowed pairs only. Take each worker's lowest cost off its row, then each
    # job's lowest remaining cost off its column. Every complete assignment
    # loses the same amount (base), so the order of assignments is unchanged
    # and all remaining costs are zero or more.
    rest = {
        w: {j: cost[w][j] for j in jobs if (w, j) not in forbidden} for w in workers
    }
    base = 0
    for w in workers:
        if not rest[w]:
            raise ValueError("a worker has no allowed job")
        low = min(rest[w].values())
        base += low
        for j in rest[w]:
            rest[w][j] -= low
    for j in jobs:
        column = [rest[w][j] for w in workers if j in rest[w]]
        if not column:
            raise ValueError("a job has no allowed worker")
        low = min(column)
        base += low
        for w in workers:
            if j in rest[w]:
                rest[w][j] -= low

    best = None
    taken = set()

    def search(waiting, total):
        nonlocal best
        if not waiting:
            if best is None or total < best:
                best = total
            return
        free = [j for j in jobs if j not in taken]
        # Lower bound on the rest: each waiting worker pays at least its
        # cheapest free job, and each free job costs at least its lowest
        # remainder above those amounts.
        bound = total
        lows = {}
        gaps = {}
        for w in waiting:
            costs = sorted(rest[w][j] for j in free if j in rest[w])
            if not costs:
                return
            lows[w] = costs[0]
            gaps[w] = costs[1] - costs[0] if len(costs) > 1 else 10 ** 9
            bound += costs[0]
        for j in free:
            over = [rest[w][j] - lows[w] for w in waiting if j in rest[w]]
            if not over:
                return
            bound += min(over)
        if best is not None and bound >= best:
            return
        # next: the worker that loses most when it misses its cheapest job
        worker = max(waiting, key=lambda w: (gaps[w], -w))
        others = [w for w in waiting if w != worker]
        allowed = [j for j in free if j in rest[worker]]
        for j in sorted(allowed, key=lambda j: (rest[worker][j], j)):
            taken.add(j)
            search(others, total + rest[worker][j])
            taken.remove(j)

    search(workers, 0)
    if best is None:
        raise ValueError("no complete assignment")
    return base + best
