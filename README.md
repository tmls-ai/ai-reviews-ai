<h1 align="center">AI reviews AI</h1>

<p align="center"><b>How does AI behave when it checks another AI's answer?</b></p>

<p align="center">
  <a href="paper/ai-reviews-ai.pdf"><b>Read the paper</b></a> ·
  <a href="#repeat-it-yourself">Repeat the results</a> ·
  <a href="data/README.md">Get the data</a> ·
  <a href="#cite">Cite</a>
</p>

<p align="center">
  <img src="media/ai-reviews-ai.gif" width="100%" alt="Animation of 648 answers passing through two checks. The blind check accepts 354 right and 29 wrong answers, so 1 in 13 accepted answers is wrong. Review accepts 398 right and 57 wrong, so 1 in 8 is wrong.">
</p>

<p align="center"><sub>This is the real data. Every dot is one answer from the study, and it lands where the check sent it.</sub></p>

## Show the answer, or hide it?

One AI answers a question. A second AI checks it. You can do that in two ways.

- **Blind.** The checker never sees the answer. It solves the task alone, and the answer
  is accepted if both match.
- **Review.** The checker sees the answer and a one-line summary, then gives its own. The
  answer is accepted if both match.

We ran both checks on the same 648 answers from three Claude models.

| | Accepted | Right | Wrong | Wrong among accepted |
|---|--:|--:|--:|--:|
| **Blind** | 383 | 354 | **29** | **7.6%** |
| **Review** | 455 | 398 | **57** | **12.5%** |

**Review let through about twice as many wrong answers. It also kept 44 more right ones.**

## Can you beat the AI?

You are at P17 and want to reach P20. The direct road costs **21**. You can also go through
P19, which costs **8** and then **7**. Which way is cheaper?

<details>
<summary><b>Show the answer</b></summary>
<br>

Through P19, for 15. This is the end of a longer route on a map of 26 places. Haiku and
Sonnet solved that map five times each and gave the direct-road total **all ten times**.
Opus gave the cheaper one three times out of three.

<img src="media/route.png" width="680" alt="The direct road from P17 to P20 costs 21 and gives a total of 159, returned by 10 of 13 solves. Going through P19 costs 8 plus 7 and gives 153, returned by 3 of 13.">

Then Haiku and Sonnet reviewed their own answer. Both kept it. A blind second try did not
help either, because it made the same mistake. Two matching answers can both be wrong.

The full task is `routing-L3-03` in [`data/tasks.jsonl`](data/tasks.jsonl).

</details>

## Which check should you use?

| If you want | In our data |
|---|---|
| Fewer wrong answers | **Blind.** 1 in 13 accepted answers was wrong, against 1 in 8 |
| To keep more right answers | **Review.** 398 right answers kept, against 354 |
| An answer every time | **One solve with more effort.** 90.9% right for USD 39.74 per 1,000 tasks. Two quick solves, plus a third call when they disagreed, gave 86.6% for USD 62.50 |

## What to keep in mind

- **Much of the gap is strictness.** Blind accepts fewer answers. When both checks keep the
  same number, ranked by the checker's confidence, each has about 7.6% wrong.
- **A blind match is still the stronger sign** that an answer is right: 1.59 times the
  likelihood ratio of a review match (interval 1.21 to 2.35, checks by the same and by
  another model). Within the same task type and size it is 1.19 (0.87 to 1.56), so part of
  it comes from the mix of tasks.
- **The tasks were chosen to be hard.** They have whole-number answers. All three models
  come from one company. We did not test coding or open questions.

## Repeat it yourself

You need Python 3.10 or later. No AI calls and no keys.

```sh
git clone https://github.com/gjija/ai-reviews-ai.git
cd ai-reviews-ai/replay
python -m pip install -r requirements.txt
python replay.py | diff - replay.txt
```

If nothing prints, your results are the same as ours.

| Folder | What is inside |
|---|---|
| [`paper/`](paper) | The PDF, its LaTeX source and 15 figures |
| [`data/`](data/README.md) | 216 tasks, the answer keys, all 7,617 attempts and the code that made the tasks |
| [`replay/`](replay/README.md) | Scripts that recompute the results |
| [`media/`](media) | The animation and [the script that draws it](media/make_gif.py) |

## Cite

```bibtex
@misc{avdimetaj2026aireviewsai,
  author = {Avdimetaj, Agon},
  title  = {How Does {AI} Behave When It Checks Another {AI}'s Answer?
            A Study of Blind Agreement and Review},
  year   = {2026},
  note   = {TMLS AI Research, preprint},
  url    = {https://github.com/gjija/ai-reviews-ai}
}
```

**Author:** Agon Avdimetaj, TMLS AI Research.
**Contributors:** Ron Mujaj, Dorjan Berishaj, Ardit Avdimetaj, Rinor Hatashi.

Code is under [MIT](LICENSE). The paper, data and figures are under [CC BY 4.0](LICENSE-DATA).
