# AI reviews AI

**How Does AI Behave When It Checks Another AI's Answer?**
A Study of Blind Agreement and Review

Agon Avdimetaj, TMLS AI Research.
Contributors: Ron Mujaj, Dorjan Berishaj, Ardit Avdimetaj, Rinor Hatashi.

[Read the paper (PDF, 36 pages)](paper/ai-reviews-ai.pdf)

## The question

One AI answers. A second AI checks. Is it better if the checker sees the answer?

- **Blind:** the checker solves the task alone. The answer is accepted if both match.
- **Review:** the checker sees the answer and a one-line summary, then gives its own
  answer. The first answer is accepted if both match.

## What we found

Three Claude models each answered 216 tasks. The same model then checked each answer.

| 648 answers | Accepted | Right | Wrong | Wrong among accepted |
|---|---|---|---|---|
| Blind | 383 (59%) | 354 | 29 | 7.6% |
| Review | 455 (70%) | 398 | 57 | 12.5% |

- Review accepts more answers, and more wrong ones.
- A blind match is stronger evidence that an answer is right. The ratio of the two
  likelihood ratios is 1.59, with an interval of 1.21 to 2.35, over checks by the
  same model and by another model.
- When both rules keep the same number of answers, ranked by the checker's confidence,
  each has about 7.6% wrong. Much of the difference is how strict the rule is.
- One solve at higher effort was right 90.9% of the time for USD 39.74 per 1,000 tasks.
  Two low-effort solves, with a third call when they disagreed, were right 86.6% of the
  time for USD 62.50.

## Limits

The tasks have whole-number answers and were chosen to cause errors. All three models
are from one vendor. The effect gets smaller when tasks of the same type and size are
compared (1.19, interval 0.87 to 1.56). We did not test coding or open questions.

## What is here

| Folder | What |
|---|---|
| [`paper/`](paper) | the PDF, its LaTeX source and the figures |
| [`replay/`](replay/README.md) | scripts that recompute the results from the outcome table |
| [`data/`](data/README.md) | the tasks, the answer keys, all 7,617 attempts and the code that made the tasks |

## Repeat the results

You need Python 3.10 or later. No model calls are made.

~~~sh
cd replay
python -m pip install -r requirements.txt
python replay.py | diff - replay.txt
~~~

No output means the results are the same.

## License

Code: [MIT](LICENSE). Data, figures, text and paper: [CC BY 4.0](LICENSE-DATA).
