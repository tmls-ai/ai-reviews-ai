"""Compare the second solvers with the keys on both renderings of every task.

    python3 -m checkers.verify TASKS.jsonl KEYS.jsonl

Prints the agreement count per family and level. The exit status is 0 only
when every solve returned the key's answer.
"""
import json
import sys

import contract
from checkers import solve


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def check(tasks, keys):
    """Return (counts, problems).

    counts maps (family, level) to [agreeing solves, solves]. problems is a
    list of text lines, one per solve that failed or differed.
    """
    answers = {}
    problems = []
    for key in keys:
        if key["task_id"] in answers:
            problems.append(f"{key['task_id']}: two keys")
        answers[key["task_id"]] = key["answer"]
    counts = {}
    for task in tasks:
        cell = counts.setdefault((task["family"], task["level"]), [0, 0])
        expected = answers.get(task["task_id"])
        if expected is None:
            problems.append(f"{task['task_id']}: no key")
        for name in ("text", "text_b"):
            cell[1] += 1
            if task.get(name) is None:
                problems.append(f"{task['task_id']} {name}: missing")
                continue
            try:
                got = contract.canon(solve(task[name]))
            except Exception as error:
                problems.append(f"{task['task_id']} {name}: {type(error).__name__}: {error}")
                continue
            if contract.equal(got, expected):
                cell[0] += 1
            else:
                problems.append(f"{task['task_id']} {name}: solver {got}, key {expected}")
    known = {task["task_id"] for task in tasks}
    for task_id in answers:
        if task_id not in known:
            problems.append(f"{task_id}: key without a task")
    return counts, problems


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    counts, problems = check(load(argv[1]), load(argv[2]))
    for (family, level), (agree, total) in sorted(counts.items(), key=str):
        print(f"{family}-L{level}  {agree}/{total}")
    for line in problems:
        print("DISAGREE " + line)
    agree = sum(cell[0] for cell in counts.values())
    total = sum(cell[1] for cell in counts.values())
    print(f"total {agree}/{total}, problems {len(problems)}")
    return 1 if problems or total == 0 else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
