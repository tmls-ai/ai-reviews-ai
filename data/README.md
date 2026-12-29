# Tasks, answers and attempts

Data for *How Does AI Behave When It Checks Another AI's Answer?
A Study of Blind Agreement and Review*.
The Python code is under the MIT License. The data are under CC BY 4.0.

The 216 synthetic tasks each have two wordings. Run these commands from this
directory with Python 3.10 or later. The first command needs a new output path.

~~~sh
python3 -m tasks.build --seed b451d18ab6f039c7 --out regenerated
cmp tasks.jsonl regenerated/tasks.jsonl
cmp keys.jsonl regenerated/keys.jsonl
python3 -m checkers.verify tasks.jsonl keys.jsonl
python3 rebuild_outcomes.py --compact . --check .
sha256sum -c SHA256SUMS
~~~

The seed uses the first 16 hex digits of the recorded measurement manifest.
The generator also contains an unused historical family. Only the six study
families in contract.FAMILIES are generated. The second solver reads task text.

Each of 7,617 attempts has one row in attempts.csv. The 8 infrastructure
failures have empty outcome measurements and were retried. Use the 7,609
successful attempts for scoring. The model identifiers small, middle and
large correspond to Haiku, Sonnet and Opus, respectively. See contract.py
for the exact model labels and the parent and effort mappings.

S1 through S5 are blind solves. A1 sees only the proposed answer alongside
the task and instructions. R1 sees the answer and summary. RX reviews the
previous model's S1 in the Haiku, Sonnet, Opus cycle. J1 adjudicates an S1
and S2 disagreement. D1 uses the second wording. X1 attempts two methods
in one call and supplies the two intermediate answers. H1, H2 and HR1 are
higher-effort counterparts of S1, S2 and R1. Some slots apply to only two models.

The confidence is the model's self-report. Costs are recorded list-price
USD per call. For total input tokens, add input_tokens, cache_write and
cache_read. Output_tokens includes thinking_tokens. Durations are in
milliseconds. The prompt hashes permit comparison to the original records.
Reconstruction of prompts that used model summaries requires the withheld
text. The export excludes prose replies, identifiers for clients and
accounts, absolute timestamps, utilization and the execution journal.
