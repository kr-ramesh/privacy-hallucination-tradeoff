# DP vs selective upweighting


## Parameters


| Parameter | Value | Meaning |
|---|---|---|
| `num_true` | 2,000 | \|T\|, the number of true facts drawn from U |
| `sample_size` | 200 | \|S\|, the training examples sampled from T with replacement |
| `gen_size` | 3,000 | \|G\|, the facts each model generates to measure the hallucination rate |
| `pareto_alphas` | 0.5, 0.9, 1.0, 1.5 | Pareto shape for how often each true fact repeats. Larger α gives a higher monofact rate (0.27 to 0.73 here). |
| `num_trials` | 3 | Repeats per α, each with a fresh T and S |
| `upweight_steps` | 0, 25, …, 200 | k, the number of training examples upweighted (steps of \|S\|/8) |
| `upweight_multipliers` | 1, 5, 10 | Extra count added per upweighted example (Algorithm 1). Only the largest is plotted. |
| `dp_sigmas` | 0, 0.1, 0.5, 1, 2 | DP noise level

