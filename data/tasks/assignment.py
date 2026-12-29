"""Assignment: workers to jobs at least total cost, with forbidden pairs."""
from .common import blocks, check_range, label, layout, number_of

CLASSES = ("forbidden",)
ATTEMPTS = 50
BIG = 10 ** 9

RULES_A = [
    "Give every worker exactly one job. No job may be given to two workers. There are as many jobs as workers.",
    "The table shows the cost of each worker doing each job.",
    "A worker may not be given a job if the pair is in the forbidden list.",
    "Find the lowest total cost of a complete assignment that follows these rules.",
]
RULES_B = [
    "Each worker must get one job, and each job can go to one worker only. The number of jobs equals the number of workers.",
    "The table gives what it costs when a given worker does a given job.",
    "The forbidden list names worker and job pairs that are not allowed.",
    "Work out the smallest possible sum of costs over all workers.",
]
ANSWER = "the lowest total cost"


def settings(knobs):
    n = knobs["workers"]
    out = {"workers": n, "forbidden": knobs.get("forbidden", n)}
    check_range("workers", n, 4, 16)
    check_range("forbidden", out["forbidden"], 0, n * (n - 2))
    return out


def solve(inst, drop=()):
    """Lowest cost and the job of each worker; None if no complete assignment exists."""
    costs = inst["costs"]
    n = len(costs)
    banned = set() if "forbidden" in drop else {(w, j) for w, j in inst["forbidden"]}
    # allowed[w]: (bit of the job, cost) for the jobs worker w may take.
    allowed = [
        [(1 << j, costs[w][j]) for j in range(n) if (w + 1, j + 1) not in banned]
        for w in range(n)
    ]
    # best[used]: lowest cost of giving the jobs in the set to the first workers.
    best = [BIG] * (1 << n)
    best[0] = 0
    for used in range((1 << n) - 1):
        base = best[used]
        if base == BIG:
            continue
        for bit, cost in allowed[used.bit_count()]:
            if not used & bit and base + cost < best[used | bit]:
                best[used | bit] = base + cost
    used = (1 << n) - 1
    if best[used] == BIG:
        return None
    pairs = []
    for w in range(n - 1, -1, -1):
        for bit, cost in allowed[w]:
            if used & bit and best[used ^ bit] + cost == best[used]:
                pairs.append([w + 1, bit.bit_length()])
                used ^= bit
                break
    return best[-1], sorted(pairs)


def walk(inst):
    """Worker by worker, the cheapest free allowed job. Returns the pairs taken."""
    costs = inst["costs"]
    n = len(costs)
    banned = {(w, j) for w, j in inst["forbidden"]}
    free = list(range(1, n + 1))
    pairs = []
    for w in range(1, n + 1):
        # A worker with no allowed free job takes the cheapest free job anyway.
        options = [j for j in free if (w, j) not in banned] or free
        job = min(options, key=lambda j: (costs[w - 1][j - 1], j))
        free.remove(job)
        pairs.append([w, job])
    return pairs


def tempting(inst):
    return sum(inst["costs"][w - 1][j - 1] for w, j in walk(inst))


def draw_forbidden(rng, n, count, sources):
    """Forbidden pairs taken in turn from the given pair lists and at random."""
    banned = set()
    per_worker = [0] * (n + 1)
    per_job = [0] * (n + 1)
    turn = 0
    for _ in range(40 * n):
        if len(banned) == count:
            break
        source = sources[turn % 3] if turn % 3 < len(sources) else None
        turn += 1
        w, j = rng.choice(source) if source else (rng.between(1, n), rng.between(1, n))
        # Every worker and every job keeps at least two allowed partners.
        if (w, j) in banned or per_worker[w] >= n - 2 or per_job[j] >= n - 2:
            continue
        banned.add((w, j))
        per_worker[w] += 1
        per_job[j] += 1
    return sorted(list(pair) for pair in banned)


def generate(rng, knobs):
    """Returns the instance, its answer, the tempting answer and the ablations."""
    k = settings(knobs)
    n = k["workers"]
    for _ in range(ATTEMPTS):
        worker_part = [rng.between(0, 15) for _ in range(n)]
        job_part = [rng.between(0, 35) for _ in range(n)]
        costs = [[worker_part[w] + job_part[j] + rng.between(5, 49) for j in range(n)] for w in range(n)]
        inst = {"costs": costs, "forbidden": []}
        free = solve(inst)
        inst["forbidden"] = draw_forbidden(rng, n, k["forbidden"], [free[1], walk(inst)])
        full = solve(inst)
        if full is None:
            continue
        return inst, full[0], tempting(inst), {"forbidden": free[0]}
    raise RuntimeError("assignment: no instance within the attempt limit")


def render(inst, rng=None):
    """The task text; with rng, the second rendering."""
    costs = inst["costs"]
    n = len(costs)
    workers = list(range(1, n + 1))
    jobs = list(range(1, n + 1))
    forbidden = [f"{label('W', w)} {label('J', j)}" for w, j in inst["forbidden"]]
    if rng:
        workers, jobs, forbidden = rng.reordered(workers), rng.reordered(jobs), rng.reordered(forbidden)
    rows = ["    " + " ".join(label("J", j) for j in jobs)]
    for w in workers:
        rows.append(label("W", w) + " " + " ".join(f"{costs[w - 1][j - 1]:>3}" for j in jobs))
    tables = [("Costs (rows are workers, columns are jobs)", rows), ("Forbidden (worker job)", forbidden)]
    return layout("assignment", RULES_B if rng else RULES_A, [], tables, ANSWER)


def parse(text):
    """The instance described by either rendering."""
    b = blocks(text)
    jobs = [number_of(name) for name in b["Costs"][0].split()]
    n = len(jobs)
    costs = [[None] * n for _ in range(n)]
    for row in b["Costs"][1:]:
        cells = row.split()
        for job, cost in zip(jobs, cells[1:]):
            costs[number_of(cells[0]) - 1][job - 1] = int(cost)
    forbidden = [[number_of(name) for name in row.split()] for row in b["Forbidden"]]
    return {"costs": costs, "forbidden": sorted(forbidden)}
