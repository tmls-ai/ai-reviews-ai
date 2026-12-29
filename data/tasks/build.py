"""Build task sets and check the generator rules.

    python3 -m tasks.build --seed S --out DIR [--per-cell N] [--knobs FILE.json] [--tasks-only]
"""
import argparse
import json
import os
from pathlib import Path

import contract

from . import arrange, assignment, count, paths, routing, schedule, selection
from .common import Rng

# Keep rejected generators available for historical checks. A study set uses only
# contract.FAMILIES, in its registered order.
MODULES = {
    "selection": selection,
    "assignment": assignment,
    "routing": routing,
    "schedule": schedule,
    "arrange": arrange,
    "paths": paths,
    "count": count,
}

# The accepted calibration file is the single source of study sizes and is frozen.
CALIBRATED_PATH = Path(__file__).resolve().parents[1] / "calibration" / "knobs.json"
_calibrated = json.loads(CALIBRATED_PATH.read_text(encoding="utf-8"))
if set(_calibrated) != set(contract.FAMILIES):
    raise ValueError("calibrated families differ from contract.FAMILIES")
if any({int(level) for level in levels} != set(contract.LEVELS)
       for levels in _calibrated.values()):
    raise ValueError("calibrated levels differ from contract.LEVELS")
KNOBS = {family: {int(level): cell for level, cell in levels.items()}
         for family, levels in _calibrated.items()}
KNOBS["arrange"] = {1: {"people": 7}, 2: {"people": 9}, 3: {"people": 11}}

# The generator rules checked by audit().
MIN_ACTIVITY = 0.30
MAX_ANSWER_SHARE = 0.25
MIN_TEMPTING_DIFFERS = 0.50


def cell_knobs(family, level, knobs=None):
    """The size settings of one cell. Level keys may be numbers or strings, as in JSON."""
    if knobs is None:
        knobs = KNOBS
    elif not any(name in knobs for name in MODULES):
        return knobs          # the settings of this one cell were passed directly
    levels = knobs[family]
    return levels[level] if level in levels else levels[str(level)]


def make_instance(family, level, seed, index, knobs=None):
    """Instance index (1, 2, ...) of a cell: the task record and its key record."""
    if index < 1:
        raise ValueError("index starts at 1")
    module = MODULES[family]
    rng = Rng(f"{seed}|{family}|{level}|{index}")
    inst, answer, tempting, parts = module.generate(rng, cell_knobs(family, level, knobs))
    text = module.render(inst)
    task = {
        "task_id": f"{family}-L{level}-{index:02d}",
        "family": family,
        "level": level,
        "index": index,
        "answer_type": "int",
        "choices": None,
        "text": text,
        "text_b": module.render(inst, rng),
        "text_sha256": contract.text_sha256(text),
    }
    key = {
        "task_id": task["task_id"],
        "answer": contract.canon(answer),
        "tempting": None if tempting is None else contract.canon(tempting),
        "knobs": module.settings(cell_knobs(family, level, knobs)),
        "ablations": {name: contract.canon(value) for name, value in parts.items()},
    }
    return task, key


def build_set(seed, out_dir, instances_per_cell=contract.INSTANCES_PER_CELL, knobs=None,
              tasks_only=False):
    """Write a new registered-family task/key set; never replace existing evidence."""
    # A failed seed command in the shell arrives here as an empty string.
    if not str(seed).strip():
        raise ValueError("seed must not be empty")
    if instances_per_cell < 1:
        raise ValueError("instances_per_cell must be positive")
    for name in ("tasks.jsonl", "keys.jsonl"):
        if os.path.exists(os.path.join(out_dir, name)):
            raise FileExistsError(f"refusing to replace {os.path.join(out_dir, name)}")
    tasks, keys = [], []
    for family in contract.FAMILIES:
        for level in contract.LEVELS:
            for index in range(1, instances_per_cell + 1):
                task, key = make_instance(family, level, seed, index, knobs)
                tasks.append(task)
                keys.append(key)
    if tasks_only:
        from checkers.verify import check
        counts, problems = check(tasks, keys)
        if problems or not counts:
            raise ValueError("independent solver verification failed; no task file written")
    os.makedirs(out_dir, exist_ok=True)
    outputs = [("tasks.jsonl", tasks)]
    if not tasks_only:
        outputs.append(("keys.jsonl", keys))
    for name, records in outputs:
        with open(os.path.join(out_dir, name), "x", encoding="utf-8", newline="\n") as f:
            for record in records:
                f.write(contract.dumps(record) + "\n")
    return tasks, keys


def audit(tasks, keys, solve=None):
    """The generator rules per cell, with the measured rates.

    solve, if given, is a second solver taking a task text; it must return the key
    answer on both renderings of every task.
    """
    key_of = {key["task_id"]: key for key in keys}
    groups = {}
    for task in tasks:
        groups.setdefault((task["family"], task["level"]), []).append(task)
    cells = {}
    for (family, level), group in sorted(groups.items()):
        n = len(group)
        rows = [key_of[task["task_id"]] for task in group]
        classes = sorted(rows[0]["ablations"])
        by_class = {
            c: sum(row["ablations"][c] != row["answer"] for row in rows) / n for c in classes
        }
        activity = sum(
            any(row["ablations"][c] != row["answer"] for c in classes) for row in rows
        ) / n
        counts = {}
        for row in rows:
            counts[row["answer"]] = counts.get(row["answer"], 0) + 1
        share = max(counts.values()) / n
        flags = []
        if any(rate < MIN_ACTIVITY for rate in by_class.values()):
            flags.append("activity")
        if share > MAX_ANSWER_SHARE:
            flags.append("answer_share")
        differs = None
        if family in contract.TEMPTING_FAMILIES:
            differs = sum(row["tempting"] != row["answer"] for row in rows) / n
            if level >= 2 and differs < MIN_TEMPTING_DIFFERS:
                flags.append("tempting")
        agree = None
        if solve is not None:
            agree = 0
            for task, row in zip(group, rows):
                answers = [contract.canon(solve(task["text"])), contract.canon(solve(task["text_b"]))]
                agree += answers == [row["answer"], row["answer"]]
            agree /= n
            if agree < 1:
                flags.append("second_solver")
        cells[f"{family}-L{level}"] = {
            "instances": n,
            "activity": activity,
            "activity_by_class": by_class,
            "top_answer_share": share,
            "tempting_differs": differs,
            "second_solver_agrees": agree,
            "flags": flags,
        }
    return {"ok": all(not cell["flags"] for cell in cells.values()), "cells": cells}


def print_audit(report):
    print(f"{'cell':<15} {'n':>4} {'active':>6} {'share':>6} {'tempt':>6}  by class / flags")
    for name, cell in report["cells"].items():
        tempt = "-" if cell["tempting_differs"] is None else f"{cell['tempting_differs']:.2f}"
        by_class = " ".join(f"{c}={rate:.2f}" for c, rate in cell["activity_by_class"].items())
        flags = "  FLAG " + ",".join(cell["flags"]) if cell["flags"] else ""
        print(f"{name:<15} {cell['instances']:>4} {cell['activity']:>6.2f} "
              f"{cell['top_answer_share']:>6.2f} {tempt:>6}  {by_class}{flags}")
    print("audit:", "pass" if report["ok"] else "FLAGGED")


def main():
    parser = argparse.ArgumentParser(description="Build a task set and print its audit.")
    parser.add_argument("--seed", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-cell", type=int, default=contract.INSTANCES_PER_CELL)
    parser.add_argument("--knobs", help="JSON file with the same shape as KNOBS")
    parser.add_argument("--tasks-only", action="store_true",
                        help="verify both renderings in memory; write no keys or key-derived audit")
    args = parser.parse_args()
    if not args.seed.strip():
        parser.error("--seed is empty")
    knobs = None
    if args.knobs:
        with open(args.knobs, encoding="utf-8") as f:
            knobs = json.load(f)
    tasks, keys = build_set(args.seed, args.out, args.per_cell, knobs, args.tasks_only)
    if args.tasks_only:
        print(f"wrote {len(tasks)} tasks; both independent solvers agree on both renderings; no keys written")
    else:
        print_audit(audit(tasks, keys))


if __name__ == "__main__":
    main()
