# Does a tiny Transformer learn polynomial long division?

A small mechanistic study: does a model learn the *algorithm* of polynomial long division,
or only patterns that hold for the problem sizes it saw during training?

## Setup
- Task: divide a polynomial by a monic linear divisor `x+b`; output `Q=...;R=...`
- Data: generated with SymPy, step-by-step solutions verified, integer coefficients (divisor, quotient and remainder drawn from [-5, 5])
- Train 20,000 / validation 2,000 / in-distribution test 2,000 / out-of-distribution test 2,000
- Train and ID: quotient degree 1-3. OOD: quotient degree 4-5
- Model: decoder-only Transformer, 2 layers, 4 heads, d_model 128, MLP 512
- Training: 5,000 steps on a Colab T4

## Main result
| Test set | Exact match |
|---|---|
| Unseen problems, same degrees (ID) | 83.4% in the training run, 85.0% on re-evaluating the best checkpoint |
| Longer quotients (OOD, degree 4-5) | 0.0% |

![ID vs OOD](results/so_region_accuracy__accuracy_ID_vs_OOD.png)

## Interpretation
The model solves unseen problems of familiar size, so it is not simply recalling training examples.
It fails completely on longer quotients, so there is no evidence that it learned the iterative algorithm.

## Follow-up experiments
- Activation analysis across checkpoints (PCA, attention entropy, ID/OOD cosine similarity)
- A 12-dimensional micro model (about 1.4% exact match on ID: too small for the task)
- Short rebalanced fine-tuning (300 steps) on synthetic larger problems: on a 100+100 sample,
  ID fell from 86% to 47% while OOD reached only 1%

## Limitations
- Short training run; validation loss was still moving. Longer training, weight decay and grokking were not ruled out here.
- One seed, one architecture size for the main result.
- The region analyses use 100 examples per split, and their ID/OOD regions are separated largely by construction
  (thresholds on degree), so they describe the gap and do not explain it.

## Files
`src/` numbered experiment scripts (written for Google Colab, comments in Turkish) · `results/` metrics and figures
