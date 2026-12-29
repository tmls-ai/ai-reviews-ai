"""Schedule: fixed-priority, non-preemptive jobs with dependencies on a limited crew."""
import heapq

from .common import blocks, check_range, label, layout, number_of

CLASSES = ("crew", "dependencies")
ATTEMPTS = 20
REACH = 5     # a job may need only jobs up to this many places before it in the hidden order

RULES_A = [
    "A crew of workers carries out the jobs below. Each job has a duration, a number of workers it occupies, and a priority number.",
    "A job that starts at time t with duration d finishes at time t + d. It keeps all its workers for that whole span and is never interrupted. A worker is on one job at a time.",
    '"X needs Y" means that X may start only when Y has finished.',
    "A job can start at a moment if it has not started yet, every job it needs has finished, and the number of free workers is at least the number it occupies.",
    "Build the schedule like this, beginning at time 0 with the whole crew free.",
    "Step 1: among the jobs that can start now, start the one with the smallest priority number; if several share that number, the one with the lowest job number. Repeat step 1 until no job can start now.",
    "Step 2: move the clock to the earliest time at which a running job finishes. Every job finishing at that time is finished and its workers are free. Go back to step 1.",
    "A job that is waiting for workers does not hold back other jobs that can start.",
    "Find the time at which the last job finishes.",
]
RULES_B = [
    "The jobs below are done by a fixed crew. For each job the table gives how long it takes, how many workers it ties up, and a priority number.",
    "Once started, a job runs without a break for its full duration and holds its workers until it ends, at start time plus duration. No worker is on two jobs at once.",
    'A line "X needs Y" says that X cannot begin before Y has ended.',
    "At a given moment a job is startable when it has not begun, all the jobs it needs have ended, and at least as many workers are free as it ties up.",
    "The schedule is fixed by the following procedure. The clock starts at 0 and all workers are free.",
    "Step 1: if some job is startable now, begin the startable job whose priority number is smallest, taking the lowest job number among equals, then do step 1 again.",
    "Step 2: when nothing is startable, advance the clock to the next moment at which a running job ends. Every job ending at that moment counts as ended and its workers as free. Continue with step 1.",
    "A job that lacks workers never blocks other startable jobs.",
    "Report the moment at which the final job ends.",
]
ANSWER = "the time at which the last job finishes"


def settings(knobs):
    n = knobs["jobs"]
    out = {"jobs": n, "crew": knobs["crew"], "links": knobs.get("links", n * 13 // 10)}
    check_range("jobs", n, 5, 60)
    check_range("crew", out["crew"], 2, 9)
    check_range("links", out["links"], 0, 5 * n)
    return out


def solve(inst, drop=()):
    """Finish time of the last job and the start time of every job."""
    jobs = inst["jobs"]
    n = len(jobs)
    crew = None if "crew" in drop else inst["crew"]
    needs = {j: set() for j in range(1, n + 1)}
    if "dependencies" not in drop:
        for a, b in inst["needs"]:
            needs[a].add(b)
    # Waiting jobs in the order they are served: priority number, then job number.
    waiting = sorted(range(1, n + 1), key=lambda j: (jobs[j - 1][2], j))
    running = []          # heap of (finish time, job)
    done = set()
    start = {}
    now = 0
    free = crew
    while waiting:
        # Step 1: start what can start now, one job at a time.
        for j in waiting:
            duration, workers, _ = jobs[j - 1]
            if needs[j] <= done and (crew is None or workers <= free):
                start[j] = now
                if crew is not None:
                    free -= workers
                heapq.heappush(running, (now + duration, j))
                waiting.remove(j)
                break
        else:
            # Step 2: nothing can start, so move to the next finish.
            if not running:
                raise ValueError("schedule: jobs left that can never start")
            now = running[0][0]
            while running and running[0][0] == now:
                j = heapq.heappop(running)[1]
                done.add(j)
                if crew is not None:
                    free += jobs[j - 1][1]
    finish = max(start[j] + jobs[j - 1][0] for j in start)
    return finish, [start[j] for j in range(1, n + 1)]


def generate(rng, knobs):
    """Returns the instance, its answer, no tempting answer and the ablations."""
    k = settings(knobs)
    n = k["jobs"]
    best = None
    for _ in range(ATTEMPTS):
        order = rng.shuffled(range(1, n + 1))     # hidden order of the jobs
        jobs = []
        for _ in range(n):
            workers = min(k["crew"], rng.weighted([(1, 45), (2, 40), (3, 15)]))
            jobs.append([rng.between(1, 9), workers, rng.between(1, 9)])
        pairs = [[order[p], order[q]] for p in range(n) for q in range(max(0, p - REACH), p)]
        needs = sorted(rng.shuffled(pairs)[:k["links"]])
        inst = {"crew": k["crew"], "jobs": jobs, "needs": needs}
        answer = solve(inst)[0]
        parts = {c: solve(inst, (c,))[0] for c in CLASSES}
        active = sum(parts[c] != answer for c in CLASSES)
        if best is None or active > best[0]:
            best = (active, inst, answer, parts)
        if active == len(CLASSES):
            break
    return best[1], best[2], None, best[3]


def render(inst, rng=None):
    """The task text; with rng, the second rendering."""
    rows = [f"{label('J', j)} {d} {w} {p}" for j, (d, w, p) in enumerate(inst["jobs"], 1)]
    needs = [f"{label('J', a)} needs {label('J', b)}" for a, b in inst["needs"]]
    if rng:
        rows, needs = rng.reordered(rows), rng.reordered(needs)
    tables = [("Jobs (name duration workers priority)", rows), ("Needs", needs)]
    return layout("schedule", RULES_B if rng else RULES_A, [("Crew", inst["crew"])], tables, ANSWER)


def parse(text):
    """The instance described by either rendering."""
    b = blocks(text)
    jobs = {}
    for row in b["Jobs"]:
        cells = row.split()
        jobs[number_of(cells[0])] = [int(x) for x in cells[1:]]
    needs = [[number_of(row.split()[0]), number_of(row.split()[2])] for row in b["Needs"]]
    return {
        "crew": int(b["Crew"]),
        "jobs": [jobs[j] for j in range(1, len(jobs) + 1)],
        "needs": sorted(needs),
    }
