# quartet

quartet tunes Triton matrix multiplications for LLM projections. On one H100, changing the set of configurations mattered more than picking a better winner: the new set cut geometric-mean latency **27%** relative to the original set, but still took **1.17× as long as `torch.matmul`**. [Replay the comparison on a CPU](#how-close-were-the-nine-wins).

[![H100 latency relative to torch by M, with the original 36 configurations, the ten new ones and both together](site/h100-by-m.svg)](https://mottopanikeiku.github.io/quartet/)

## Selection or kernel choice?

For each of 96 named workloads (84 distinct shapes), I picked the fastest correct configuration on pass 1 and timed that choice on pass 2. The tables give geometric means of **Triton / torch** median latencies on pass 2. Lower is better. These are warmed FP16 matmul calls, not model or serving latency.

The [four-GPU audit](results/action-set-audit.json) compares the original 36 configurations. The last column asks how much lower latency could have been if I'd known all 36 pass-2 times in advance. That's a hindsight comparison, not a deployable tuner.

| GPU | Triton / torch | Selected latency above pass-2 minimum |
|---|---:|---:|
| T4 | 3.84× | 0.65% |
| A10 | 1.02× | 0.32% |
| L4 | 0.99× | 0.37% |
| H100 | 1.61× | 0.08% |

In a **separate H100 session**, I remeasured the original set alongside ten new configurations: four larger tiles, two persistent TMA configurations and four split-K variants for M = 1, 7 or 31. The combined set also chooses on pass 1, not by looking at pass 2.

| H100 kernel set | Triton / torch | Workloads faster than torch |
|---|---:|---:|
| Original 36 | 1.608× | 0 of 96 |
| New configurations | 1.174× | 9 of 96 |
| Both | 1.173× | 9 of 96 |

The new set beat the old one on 95 of 96 workloads. Against torch, six wins came from split-K and three from larger tiles. The [largest lead](results/action-expansion-summary.json) was 5.5% lower latency for Qwen2.5-7B's FFN-down projection at M = 1.

## How it works

- 36 Triton configurations vary tile sizes, warps, pipeline stages and program ordering.
- For smaller tuning budgets, a linear Thompson sampler shares a latency model across workloads. In a [separate H100 replay](results/tuner-comparison.md) with eight probes per workload, the exhaustive pick's latency divided by the sampler's was 0.997. That comparison uses the original 36, not the expanded set.
- Split-K splits the reduction across programs, writes FP32 partial tiles and sums them in a second kernel, and the timings include both launches and the workspace allocation.
- The expansion run used Torch 2.8.0 and Triton 3.4.0. Timing includes output allocation; compilation is separate. See the [protocol](docs/action-expansion.md) for correctness tolerances and timing windows.

## How close were the nine wins?

Use a **full checkout** with Python 3.11–3.13. The wheel and source distribution
provide the library and `quartet` CLI, not the replay scripts, tests or saved
measurements. From the repository root, run `uv sync --locked` once (requires
[uv](https://docs.astral.sh/uv/) and either cached packages or network access).
Then replay the [H100 measurements](results/action-expansion-raw.json) offline on a CPU:

```sh
uv run --offline --no-sync python scripts/analyze_action_expansion.py --win-audit new
```

The JSON audit identifies the input by SHA-256 and checks the recorded protocol,
timing order, diagnostics and pass-1 choices without rewriting the report.
Each session must have enough time for its recorded compilation and timing
intervals. The original run predates run IDs but records the full protocol.
The raw rows lack the tensors needed to repeat the elementwise correctness check.

`old_new_comparison.geometric_mean_new_to_old` is 0.730: the 27% reduction uses the **old set**, not torch, as its denominator. For the comparison with torch, read `bank1_to_bank2` by row. Of 11 wins on the selection pass, 8 were
still wins on the scoring pass. One more workload flipped the other way,
giving **9 wins, 1 tie and 86 losses**. `not_win` includes ties; `unscored`
means the first pass lacked a usable torch comparison.

The `wins` list starts with the smallest absolute lead. `median_margin_us`
is how much extra latency would erase the win, not measured dispatch
overhead. For **2 of the 9 wins**, `spread_gap_us` is positive: even the
candidate's p80 was below torch's p20 on the scoring pass. That's a
description of timing spread, not a significance test.

**Seven leads were under 1 µs.** For every workload on both passes, I timed
`torch.matmul` first and shuffled only the Triton candidates. This run cannot
rule out a systematic timing-order effect at that scale.

Use `--win-audit old` for the original 36 or `--win-audit union` for the
choice between the sets made on pass 1. All three use the same comparable
named workloads, including projections that share a shape.

## Run it

To replay a transfer policy on saved A10 and L4 measurements:

```sh
uv run --offline --no-sync quartet compare benchmarks/data/measurements.jsonl.zst --source A10 --target L4 --max-budget 8 --seeds 1 --output artifacts/a10-to-l4.json
uv run --offline --no-sync python scripts/build_site.py --check
```

`--seeds 1` is a quick example; use `--seeds 30` for the full comparison. To inspect the H100 collection plan **without running it**:

```sh
uv run --offline --no-sync python scripts/collect_action_expansion.py --run-id h100-repeat-1 --gpu H100 --dry-run
```

To resume an interrupted collection, use the same run ID and source commit. A different commit requires a new run ID, even if the package files are unchanged.

See the [original kernel](src/quartet/kernel.py), [additional kernels](src/quartet/action_expansion.py) and [four-GPU measurements](benchmarks/data/). The code is MIT licensed.

The package was called heliostune before it was renamed to quartet, so older links and the identifiers inside the saved results still use that name.
