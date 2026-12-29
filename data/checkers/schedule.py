"""Schedule: the clock moves one unit at a time."""
from .reader import label, number, row


def parse(fields, tables):
    crew = number(fields["Crew"])
    jobs = {}
    for words in tables["Jobs"]:
        name, duration, workers, priority = row(words, [None] * 4, "Jobs")
        job = label(name, "J")
        if job in jobs:
            raise ValueError(f"job {name} listed twice")
        jobs[job] = (number(duration), number(workers), number(priority))
        if jobs[job][0] < 1:
            raise ValueError(f"job {name} has no duration")
    needs = {job: set() for job in jobs}
    for words in tables["Needs"]:
        x, _, y = row(words, [None, "needs", None], "Needs")
        x, y = label(x, "J"), label(y, "J")
        if x not in jobs or y not in jobs:
            raise ValueError(f"unknown job in {' '.join(words)!r}")
        needs[x].add(y)
    return crew, jobs, needs


def solve(fields, tables):
    crew, jobs, needs = parse(fields, tables)
    # smallest priority number first, then lowest job number
    queue = sorted(jobs, key=lambda job: (jobs[job][2], job))
    ends = {}        # job -> finish time, set when it starts
    running = set()
    done = set()
    free = crew
    clock = 0
    while len(done) < len(jobs):
        for job in sorted(running):
            if ends[job] == clock:
                running.remove(job)
                done.add(job)
                free += jobs[job][1]
        # start one job at a time until none can start
        while True:
            for job in queue:
                if job not in ends and needs[job] <= done and jobs[job][1] <= free:
                    break
            else:
                break
            ends[job] = clock + jobs[job][0]
            running.add(job)
            free -= jobs[job][1]
        if not running and len(done) < len(jobs):
            raise ValueError("some job can never start")
        clock += 1
    return max(ends.values()) if ends else 0
