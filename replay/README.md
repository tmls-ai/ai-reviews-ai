# How Does AI Behave When It Checks Another AI's Answer? A Study of Blind Agreement and Review

**Suggested citation**

Agon Avdimetaj (2026). *How Does AI Behave When It Checks Another AI's Answer?
A Study of Blind Agreement and Review*. TMLS AI Research, preprint and supplementary materials,
version of 29 December 2026.

## Reproduce the estimates

Run in this directory with Python 3.10 or later. Once NumPy is installed,
all analyses run offline without model calls.

~~~sh
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python replay.py | diff - replay.txt
python recurrent.py | diff - recurrent.txt
~~~

Each successful `diff` prints nothing. Replay and recurrence outputs matched
across Python 3.12 with NumPy 2.3.5 and Python 3.13 with NumPy 2.2.4.

The blind-to-review ratio of positive likelihood ratios is 1.58829
[1.20928, 2.34962]. On 265 disagreements, the mean accuracy gain across
models for adjudication over the tie-break is 0.23183 [0.16865, 0.29400].
Risk is the fraction of accepted answers that are incorrect. Risk gaps
subtract blind agreement from review.

Two longer checks reproduce the nested bootstrap and the post hoc simulation.

~~~sh
python intervals.py --nested | diff - nested.txt
python recalibrate.py --verify-inputs outcomes.csv | diff - recalibration.csv
~~~

The nested bootstrap uses 10,000 outer samples and 2,000 inner samples each.
It checks coverage of the empirical population ratio and the half-corrected
statistic separately. The simulation uses 10,000 studies per scenario and
10,000 resamples per study. Use `--workers 1` for serial execution. Under each
null, either direction counts as rejection. Power counts only rejections
favoring blind agreement.

## Analyses

* `replay.py` reads `outcomes.csv` and calls `intervals.py` for alternative
  interval estimates, `coverage.py` for confidence-ranked risk curves and
  `policy.py` for costs, token use and candidate assignment. At the full quota
  of 383 accepts, review admits 29.018 expected errors. Uniform selection
  within confidence ties permits realized counts from 22 to 34.
* `recurrent.py` evaluates all subsets of 20 recurrent errors under two
  separate changes, dropping the affected tasks or allowing a second correct
  answer. Its interval holds the minimizing additional-credit subset fixed
  and excludes selection uncertainty.
* `subsets.csv` reports the full results for the first and last six blocks and
  each family omission. The ledger supports nine contrasts. The remaining
  contrasts require additional task labels or voting records. `order.pdf`
  uses a different split, comparing false completion on odd and even instances. Units labelled points in the CSV are percentage points. Halves use the first or last six blocks. Each omission excludes one family. The model and interaction rows are log contrasts. The paper defines H1 through H5 in the secondary analyses.

The rendered captions are supplemented by plain text in figures.txt.
The PDF is untagged. All fifteen figures have separate descriptions in reading
order, also supplied as alternative-text fields in the TeX source.

### Detailed tables

* policies.csv gives the designated-order calls, requests, token use, costs
  including the initial call and outcomes for each policy. False completion
  divides incorrect accepts by all tasks. Risk divides them by accepts.
* rates.csv gives conditional acceptance rates, coverage, risk, the positive
  likelihood ratio (LR+) and costs. Detection is one minus rho. False alarm
  is one minus alpha. The reverse flag identifies three additional descriptive
  blind directions. The three designated cross-model blind rows also include
  a log checker effect averaged over both rules relative to the candidate's
  own model, with finite-cell intervals widened by sqrt(12/11).
* lr_ranges.csv gives the geometric mean of corrected model-specific LR+
  values alongside coverage, the LR+ from summed counts and size ranges.

In these files rates are fractions. Empty denominators give "not defined".
Bounds in *_upper95 are one-sided exact binomial bounds for zero events
under independence, otherwise blank. Likelihood ratios use half-counts.

## Data dictionary

### outcomes.csv

The 216 tasks are ordered by `family`, `size` (1–3) and `ordinal` (1–12). Each
has one candidate per `model`, ordered by `small` (Haiku), `middle` (Sonnet)
and `large` (Opus). The next model in this cycle provides the other-model
checks. Indicators are binary. Empty fields
mark calls outside the Opus design.

* `s1_correct` through `s5_correct` record exact correctness of blind solves.
  Haiku and Sonnet have five solves each, Opus three. S1 supplies the candidate
  regardless of start order.
* `s2_match`, `s3_match`, `a1_match` and `r1_match` record exact agreement
  with S1 for the second and third blind solves, answer-only check and review.
  The replay uses `a1_match` for the component and family-transfer analyses.
  `other_blind_match` and `other_review_match` use the next model's S1 and review.
* `adjudication_correct` and `tiebreak_correct` score S1–S2 disagreements.
  Both equal zero on agreement. The tie-break returns the majority of S1, S2
  and S3, defaulting to S1 if all three differ. `r1_correct` scores the
  review's returned answer, including replacements.
* `s1_rank` orders candidate confidence within model. `s2_rank` and `r1_rank`
  order checker confidence among the respective matches. Higher ranks mean
  higher confidence, ties retain equal ranks and zero marks a nonmatch.
* `high_correct` scores one higher-effort solve. `high_blind_match` and
  `high_review_match` record agreement with that solve for Haiku and Sonnet.
* `same_matches` among `same_slots` counts other blind solves matching S1
  within the model. `cross_matches` among `cross_slots` counts matching
  blind solves of the next model.
* `within_error_pairs` counts unordered pairs returning the same incorrect
  answer. `across_error_pairs` uses all combinations with the next model.
  These counts include S1. The denominator is all pairs with two errors.
* `high_usd` and `adjudication_policy_usd` cover one higher-effort solve and
  two low-effort solves plus adjudication on disagreement, respectively.
  `review_added_usd` and `third_added_usd` cover S2 plus review or S3 on
  agreement, excluding S1. Costs use the vendor's list prices on 14 November
  2026. Policies reuse calls, so their costs are not additive.

### Additional inputs

* `policy.csv` indexes the 648 outcome rows from 1. `s1_output`, `high_output`
  and `policy_output` count output tokens including reasoning for S1, the
  higher-effort solve and the adjudication policy. `s1_first` indicates S1
  started first among blind solves. `output_delta`, `thinking_delta` and
  `wall_ms_delta` subtract the mean of the other blind solves from S1 in
  output tokens, reasoning tokens and elapsed milliseconds.
* `recurrent.csv` derives from archived answers and cannot be regenerated
  from `outcomes.csv`. `task_row` indexes the 216 distinct tasks from 1.
  `occurrences` counts the selected incorrect integer across 13 blind solves.
  Model columns flag matching S1 answers.

## Resampling

Each of 10,000 replicates resamples tasks within family and size, retaining all
models and paired decisions. The primary stream uses PCG64 seed 20261110 in
CSV order. The retrospective stream uses seed 20261210 in the original analysis
order of selection, assignment, routing, schedule, count and paths, visiting
sizes 1–3 within each. Family transfer restarts PCG64 at 20261210 and calls
`rng.multinomial(12, [1/12] * 12, size=(10000, 6, 3))` once, in replicate,
CSV family, size and ordinal order. Each replicate refits every training fold.

The decision interval multiplies distances to the two percentiles by 1.10
on the log scale. The adjudication gain, task-size estimates, equal-size
mean, higher-effort agreement comparison and family omissions use
`sqrt(12/11)`. Run halves use `sqrt(6/5)`. Each subset restarts the primary
stream. Unless otherwise labeled, retrospective intervals use the ordinary
2.5th and 97.5th percentiles.

## Scope and licensing

This supplement supports outcome-level replay. It contains no task text,
answers or keys. Raw confidence values, prompts and execution logs are also
excluded. The tasks, keys and per-attempt table for independent checks are at
https://github.com/gjija/ai-reviews-ai. Development inputs are documented
constants in `policy.py` and `recalibrate.py`. The calibration that determined
the 1.10 factor before evaluation used a different simulator, which is
not included.

The Python code is under the MIT License. The data files, figures and documentation
are under CC BY 4.0.
