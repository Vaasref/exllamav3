# DADDy sampling

DADDy (Distribution Accurate Decoding Decision policy) tracks probability budgets
across eight token bins and favors eligible speculative proposals when their bin
has credit available. It is a heuristic: it does not preserve the wrapped sampler's
exact token distribution or guarantee faster decoding.

## How it works

DADDy uses the distribution remaining after penalties, temperature, filtering,
and constraints. Tokens are assigned by probability relative to the most likely
eligible token; credit is earned from their actual normalized probabilities.

| Bin | Probability relative to the most likely token |
|---|---|
| 0 | 0–3% |
| 1 | 3–8% |
| 2 | 8–15% |
| 3 | 15–23% |
| 4 | 23–32% |
| 5 | 32–45% |
| 6 | 45–65% |
| 7 | 65–100% |

Bin membership is recomputed each step. Internal boundaries belong to the higher
bin: exactly 3% belongs to bin 1.

1. Add each bin's total probability mass to its stored balance.
2. A populated bin is open when `balance + overdraft > 0`.
3. Accept an eligible speculative proposal directly if its bin is open.
   Otherwise, draw a bin weighted by positive available credit, then draw a token
   proportionally within it. If all populated bins are closed, use those with the
   greatest balance, giving tied bins equal weight.
4. Spend one credit from the selected bin. This may leave a negative balance;
   future probability mass replenishes it. Empty bins retain their balances.

On fallback with a supplied proposal, DADDy boosts small selection shares and
reduces weights near bin 2 and the eligible proposal's bin to preserve credit for
later proposals. These adjustments do not affect balances or direct acceptance.

## Usage

Wrap a supported sampler and pass it to a job; each job owns independent balances:

```python
from exllamav3 import ComboSampler, DADDySampler, Job

sampler = DADDySampler(ComboSampler(temperature=0.8, min_p=0.08))
job = Job(input_ids=prompt_ids, sampler=sampler, max_new_tokens=256)
generator.enqueue(job)
```

For chat, add `--daddy` to the usual sampling options, with or without speculative
decoding. Set overdraft with `--daddy --daddy-overdraft 0.5` (or `-daddy-o 0.5`).
The existing speculative-decoding evaluator accepts the same options.

## Overdraft

`DADDySampler(sampler, overdraft=0.5)` lowers the opening threshold without adding
to stored balances. The default is `0.0`; finite values from `0.0` through `5.0`
are accepted. With `0.5`, balances above `−0.5` are open; exactly `−0.5` is closed.
Selection still spends one, so this threshold is not a hard debt limit.

Overdraft can increase proposal acceptance and alter output quality substantially;
values above one are especially experimental. Greater acceptance does not guarantee
higher throughput. A nonzero CLI overdraft requires `--daddy`.

## Compatibility

Rebuild the native extension after installing the sampler changes. DADDy requires
the fused sampler (`EXL3_FUSED_SAMPLER` must not be `0`) and a supported pipeline:
categorical, greedy, min-P, top-K, top-P, or ComboSampler, including supported
penalties and biases. Active Adaptive-P and XTC are unsupported. Without a wrapped
sampler, DADDy uses `DefaultSampler`.
