"""Shared records and rules for the completion-checks study.

Every other module imports this one; this one imports nothing from the study.
The rules here are part of the measurement and are frozen with it.
"""
import hashlib
import json

MODELS = {
    "small": "claude-haiku-5-5",
    "middle": "claude-sonnet-5-5",
    "large": "claude-opus-5-5",
}
MODEL_KEYS = ("small", "middle", "large")

# Every retained calibration attempt reports this version; use it for development
# and the protected run too. A different client is an infra failure.
CLIENT_VERSION = "2.1.322"

# A block does not start at or above this seven-day usage level.
USAGE_STOP = 0.85
# No new block of the protected run starts at or after this time; a block begun earlier
# may finish and count (PROTOCOL.md section 9).
RUN_END_UTC = "2026-11-24T00:00:00Z"
# A block begun before RUN_END_UTC is recorded incomplete only if it is not complete by
# this time (PROTOCOL.md section 9).
LAST_BLOCK_DEADLINE_UTC = "2026-12-01T00:00:00Z"

FAMILIES = ("selection", "assignment", "routing", "schedule", "count", "paths")
TEMPTING_FAMILIES = ("selection", "assignment", "routing")
LEVELS = (1, 2, 3)
INSTANCES_PER_CELL = 12

# Cross review: checker model -> the model whose S1 it checks.
CROSS_CANDIDATE = {"middle": "small", "large": "middle", "small": "large"}

# Slots collected for every task, per model. J1 is added only when S1 != S2.
FIXED_SLOTS = {
    "small": ("S1", "S2", "S3", "S4", "S5", "A1", "R1", "RX", "X1", "D1", "H1", "H2", "HR1"),
    "middle": ("S1", "S2", "S3", "S4", "S5", "A1", "R1", "RX", "X1", "D1", "H1", "H2", "HR1"),
    "large": ("S1", "S2", "S3", "A1", "R1", "RX", "X1", "H1"),
}
# Slots collected for a public anchor item, per model.
ANCHOR_SLOTS = ("S1", "S2", "R1", "RX")

# Thresholds at which the self-report gate is tabulated as policy "self_report@<t>".
SELF_REPORT_THRESHOLDS = (0.5, 0.8, 0.9, 0.95, 0.99, 1.0)

HIGH_EFFORT_SLOTS = ("H1", "H2", "HR1")
TIMEOUT_SECONDS = {"low": 900, "high": 1800}

# What each dependent slot is shown. "other:S1" is the S1 of CROSS_CANDIDATE[model].
PARENTS = {
    "A1": ("S1",),
    "R1": ("S1",),
    "RX": ("other:S1",),
    "HR1": ("H1",),
    "J1": ("S1", "S2"),
}

OUTCOMES = ("ok", "invalid", "refusal", "infra")
ANSWER_TYPES = ("int", "choice", "yesno")


def effort_of(slot):
    return "high" if slot in HIGH_EFFORT_SLOTS else "low"


def call_id(task_id, model_key, slot):
    return f"{task_id}/{model_key}/{slot}"


def canon(answer, answer_type="int"):
    """Canonical form of an answer, or None if it is not a valid answer of that type."""
    if answer is None or isinstance(answer, bool):
        return None
    if answer_type == "int":
        if isinstance(answer, int):
            return str(answer)
        if isinstance(answer, float):
            if answer != answer or answer in (float("inf"), float("-inf")):
                return None
            return str(int(answer)) if answer == int(answer) else None
        text = str(answer).strip().replace(",", "").replace(" ", "")
        try:
            return str(int(text))
        except ValueError:
            return None
    text = str(answer).strip().lower().strip("().")
    if answer_type == "yesno":
        return text if text in ("yes", "no") else None
    if answer_type == "choice":
        return text if len(text) == 1 and text.isalpha() else None
    raise ValueError(f"unknown answer type {answer_type}")


def equal(a, b):
    """Two canonical answers are equal. A missing answer equals nothing."""
    return a is not None and b is not None and a == b


def needs_adjudication(s1, s2):
    """J1 is issued exactly when the first two blind solves do not agree."""
    return not equal(s1, s2)


def text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dumps(record):
    """One canonical JSON line: sorted keys, no spaces, UTF-8 kept."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# Record shapes. Plain dicts are used on disk; these lists name the required keys.

TASK_KEYS = (
    "task_id",      # "<family>-L<level>-<index:02d>" or "anchor-<name>-<index>"
    "family",
    "level",        # 1..3, or 0 for anchor items
    "index",        # 1..12 for generated tasks, which is the block number; position in the source file for anchor items
    "answer_type",  # one of ANSWER_TYPES
    "choices",      # list of allowed letters for "choice", else None
    "text",         # what the solver is shown
    "text_b",       # second rendering for D1, or None
    "text_sha256",
)

# Never given to the runner.
KEY_KEYS = (
    "task_id",
    "answer",       # canonical string
    "tempting",     # canonical string or None
    "knobs",        # size settings used
    "ablations",    # {constraint class: canonical answer without it}
)

REPLY_KEYS = (
    "summary",
    "answer",         # canonical string or None
    "confidence",     # float in [0, 1] or None
    "first_answer",   # X1 only, canonical string or None
    "second_answer",  # X1 only
)

CALL_KEYS = (
    "call",          # call_id
    "attempt",       # 1, 2, ...
    "final",         # True on the one attempt that settles the call; that attempt is ok or invalid
    "outcome",       # one of OUTCOMES
    "error",         # short label of what went wrong (timeout, refusal, usage_limit, ...), None when ok
    "parents",       # list of call ids shown to this call
    "prompt_sha256",
    "effort",
    "reply",         # dict with REPLY_KEYS, or None
    "requests",      # model requests made inside the call
    "safety_stops",  # count of safeguard stops inside the call
    "stop_reason",
    "served_model",
    "usage",         # {"in", "cache_write", "cache_read", "out", "thinking"}
    "cost_usd",
    "api_ms",
    "wall_ms",
    "started",       # UTC, ISO 8601
    "client",        # client version
    "utilization",   # seven-day usage level reported with the call, or None
)

POLICY_KEYS = (
    "task_id",
    "model",       # model key, or "candidate>checker" for cross policies
    "policy",      # the self-report gate is "self_report@<t>"
    "status",      # "accepted" or "unresolved"
    "answer",      # canonical string or None
    "correct",
    "used",        # list of call ids the policy consumed
    "calls",
    "requests",
    "in_tokens",
    "out_tokens",
    "cost_usd",
)
