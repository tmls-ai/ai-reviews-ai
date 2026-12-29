"""Derive both outcome files from fixed tasks, keys and all attempt records.

Run from v2 with python3 -m review.rebuild_outcomes. The default checks the
released CSVs byte for byte. To write a fresh pair, add --out NEW_DIRECTORY.
A compact deposit can be used instead with --compact DIRECTORY.
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from decimal import Decimal
import gzip
from io import StringIO
from itertools import combinations, product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("small", "middle", "large")
FAMILIES = ("assignment", "count", "paths", "routing", "schedule", "selection")
SLOTS = ("S1", "S2", "S3", "S4", "S5")
TASKS = list(product(FAMILIES, range(1, 4), range(1, 13)))
OUTCOME_FIELDS = (
    "family,size,ordinal,model,s1_correct,s2_match,a1_match,r1_match,"
    "other_blind_match,other_review_match,adjudication_correct,tiebreak_correct,"
    "s3_match,s1_rank,s2_rank,r1_rank,s2_correct,r1_correct,high_correct,s3_correct,"
    "s4_correct,s5_correct,high_blind_match,high_review_match,same_matches,same_slots,"
    "cross_matches,cross_slots,within_error_pairs,across_error_pairs,"
    "high_usd,adjudication_policy_usd,review_added_usd,third_added_usd"
).split(",")


@dataclass(frozen=True)
class Call:
    answer: str
    confidence: float
    cost: Decimal


def csv_bytes(columns, rows):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue().encode("ascii")


def raw_attempts(directory):
    for model in MODELS:
        with gzip.open(directory / f"calls-{model}.jsonl.gz", "rt", encoding="utf-8") as f:
            for row in map(json.loads, f):
                if row["call"].split("/")[1] != model:
                    raise ValueError("Attempt in the wrong model file")
                if row["final"] != (row["outcome"] == "ok"):
                    raise ValueError("Expected successful finals or infrastructure retries")
                yield row


def compact_attempts(directory):
    with (directory / "attempts.csv").open(newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            yield {
                "call": "/".join(row[k] for k in ("task_id", "model", "slot")),
                "attempt": int(row["attempt"]), "outcome": row["outcome"],
                "reply": {"answer": row["answer"], "confidence": row["confidence"]},
                "cost_usd": row["cost_usd"],
            }


def collect(attempts):
    """Accept exactly the observed design, counting successful retries once."""
    grouped = defaultdict(dict)
    for row in attempts:
        name, attempt = row["call"], row["attempt"]
        if attempt in grouped[name]:
            raise ValueError("Repeated attempt")
        grouped[name][attempt] = row
    if len(grouped) != 7609 or sum(map(len, grouped.values())) != 7617:
        raise ValueError("Unexpected number of calls or attempts")
    by_task = defaultdict(dict)
    for name, records in grouped.items():
        if sorted(records) != list(range(1, len(records) + 1)):
            raise ValueError("Nonconsecutive attempt numbers")
        if any(records[n]["outcome"] != "infra" for n in range(1, len(records))):
            raise ValueError("Unexpected earlier attempt outcome")
        final = records[len(records)]
        if final["outcome"] != "ok":
            raise ValueError("Unresolved call")
        reply = final["reply"]
        answer, confidence = reply["answer"], float(reply["confidence"])
        if str(int(answer)) != answer or not 0 <= confidence <= 1:
            raise ValueError("Invalid integer answer or confidence")
        cost = Decimal(str(final["cost_usd"]))
        # The client serialized list-price dollars as binary floats.
        rounded = cost.quantize(Decimal("0.00000001"))
        if not cost.is_finite() or cost < 0 or abs(cost - rounded) > Decimal("1e-14"):
            raise ValueError("Expected a nonnegative price in units of 1e-8 USD")
        task, model, slot = name.split("/")
        by_task[task, model][slot] = Call(answer, confidence, rounded)
    return by_task


def read_inputs(directory, compact=False):
    run = directory if compact else directory / "run"
    key_file = directory / "keys.jsonl" if compact else directory / "keys" / "keys.jsonl"
    with (run / "tasks.jsonl").open(encoding="utf-8") as f:
        tasks = list(map(json.loads, f))
    with key_file.open(encoding="utf-8") as f:
        keys = list(map(json.loads, f))
    tasks.sort(key=lambda t: (t["family"], t["level"], t["index"]))
    if [(t["family"], t["level"], t["index"]) for t in tasks] != TASKS:
        raise ValueError("Expected 12 tasks in every family and size")
    ids = [f"{family}-L{size}-{i:02}" for family, size, i in TASKS]
    if [t["task_id"] for t in tasks] != ids or sorted(k["task_id"] for k in keys) != ids:
        raise ValueError("Tasks and keys must cover the expected identifiers exactly once")
    calls = collect(compact_attempts(run) if compact else raw_attempts(run))
    if set(calls) != set(product(ids, MODELS)):
        raise ValueError("Unexpected task or model in calls")
    for (_, model), block in calls.items():
        expected = {"S1", "S2", "S3", "A1", "R1", "RX", "X1", "H1"}
        if model != "large":
            expected.update(("S4", "S5", "H2", "HR1", "D1"))
        if block["S1"].answer != block["S2"].answer:
            expected.add("J1")
        if set(block) != expected:
            raise ValueError("Inconsistent call slots or adjudication trigger")
    return ids, {k["task_id"]: k for k in keys}, calls


def rank_confidence(ids, calls):
    """Dense ranks for each model and slot, restricted to matches for S2 and R1."""
    ranks = {}
    for model, slot in product(MODELS, ("S1", "S2", "R1")):
        scores = {}
        for task in ids:
            block = calls[task, model]
            if block[slot].answer == block["S1"].answer:
                scores[task] = block[slot].confidence
        levels = {v: i for i, v in enumerate(sorted(set(scores.values())), 1)}
        for task, score in scores.items():
            ranks[task, model, slot] = levels[score]
    return ranks


def blind_answers(block):
    return [block[slot].answer for slot in SLOTS if slot in block]


def tie_break(first, second, third):
    """On disagreement S3 may confirm S2. If all differ the fallback is S1."""
    return second if third == second else first


def outcomes(ids, keys, calls):
    ranks = rank_confidence(ids, calls)
    for coord, task in zip(TASKS, ids):
        truth = keys[task]["answer"]
        for j, model in enumerate(MODELS):
            block, other = calls[task, model], calls[task, MODELS[(j + 1) % 3]]
            same, cross = blind_answers(block), blind_answers(other)
            first, second, third = same[:3]
            match = first == second
            adjudication = block.get("J1")
            high = block["H1"].answer
            review = block["R1"].answer
            bits = [
                first == truth, match, block["A1"].answer == first, review == first,
                cross[0] == first, other["RX"].answer == first,
                not match and adjudication.answer == truth,
                not match and tie_break(first, second, third) == truth, third == first,
            ]
            order = [ranks.get((task, model, slot), 0) for slot in ("S1", "S2", "R1")]
            scores = [second == truth, review == truth, high == truth, third == truth]
            optional = [""] * 4 if model == "large" else [
                int(same[3] == truth), int(same[4] == truth),
                int(block["H2"].answer == high), int(block["HR1"].answer == high),
            ]
            counts = [
                same[1:].count(first), len(same) - 1, cross.count(first), len(cross),
                sum(a == b != truth for a, b in combinations(same, 2)),
                sum(a == b != truth for a, b in product(same, cross)),
            ]
            costs = [
                block["H1"].cost,
                block["S1"].cost + block["S2"].cost + (0 if match else adjudication.cost),
                block["S2"].cost + (block["R1"].cost if match else 0),
                block["S2"].cost + (block["S3"].cost if match else 0),
            ]
            yield [*coord, model, *map(int, bits), *order, *map(int, scores),
                   *optional, *counts, *(f"{v:.8f}" for v in costs)]


def recurrent(ids, keys, calls):
    """Rank non-key answers, excluding the tempting and each ablated solution."""
    candidates = []
    for index, task in enumerate(ids, 1):
        key = keys[task]
        exclude = {key["answer"], key["tempting"], *key["ablations"].values()}
        freq = Counter(a for model in MODELS for a in blind_answers(calls[task, model]))
        for value, count in freq.items():
            if count > 1 and value not in exclude:
                candidates.append((-count, task, value, index))
    # The registered tie order uses lexical task IDs, then canonical answer strings.
    for neg, task, value, index in sorted(candidates)[:20]:
        yield [index, -neg, *(int(calls[task, m]["S1"].answer == value) for m in MODELS)]


def rebuild(directory, compact=False):
    inputs = read_inputs(directory, compact)
    return {
        "outcomes.csv": csv_bytes(OUTCOME_FIELDS, outcomes(*inputs)),
        "recurrent.csv": csv_bytes(["task_row", "occurrences", *MODELS], recurrent(*inputs)),
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--compact", type=Path, help="Read the compact attempt file and keys")
    action = args.add_mutually_exclusive_group()
    action.add_argument("--check", type=Path, help="Directory holding both reference CSVs")
    action.add_argument("--out", type=Path, help="Write into a new directory")
    opts = args.parse_args()
    files = rebuild(opts.compact or ROOT / "data/protected", compact=opts.compact is not None)
    if opts.out:
        opts.out.mkdir(mode=0o700)
    for name, data in files.items():
        if opts.out:
            (opts.out / name).write_bytes(data)
            print(f"{name}: wrote {len(data.splitlines()) - 1} rows")
        elif data != ((opts.check or ROOT / "paper/anc") / name).read_bytes():
            raise SystemExit(f"{name}: byte mismatch")
        else:
            print(f"{name}: {len(data.splitlines()) - 1} rows, byte-identical")


if __name__ == "__main__":
    main()
