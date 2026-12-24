# The eight-sequence limit on an M1 Max

**At eight clients there was no consistent throughput gain. At sixteen
clients the same limit cut throughput by about 30% in both launch orders,
even as tokens within a stream arrived faster.** For this workload I would
leave the engine default in place when optimizing throughput or time to
first token. If the application values short gaps within a response, test
that against the longer initial wait at the intended peak load.

This is [Challenge 1](https://github.com/inferphysics/lamport/issues/32)
on one [24-core M1 Max GPU](machines/m1-max-24.yaml) with 32 GB unified
memory, vLLM 0.35.0, vllm-metal 0.35.0 and Qwen3-0.6B-Base in FP16.
[Reproduce the runs](REPRODUCE.md) or verify the published records without
a GPU in the Lamport development environment.

```sh
python experiments/hackathon/score.py bench experiments/m1_max_ab/ab.json
python experiments/m1_max_ab/replay.py
python experiments/m1_max_ab/provenance.py
```

## Planned load of eight clients

The [score fixed in advance](PROTOCOL.md#comparisons-and-stopping-rule)
is **1.017×** the default output rate, 95% interval **0.921–1.129**.
The first run's median time to first token (TTFT) increased by 36.5 ms.
The remaining rows are restarts. Tables always list default (D) then
plan (P), regardless of launch order. All times are milliseconds.
TPOT measures time per output token after the first.

| Data | Order | Output tokens/s D / P | P/D, 95% interval | Mean TPOT D / P | Median TTFT D / P | p99 TTFT D / P | Peak D / P |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [ab.json](ab.json) | DP | 134.86 / 137.15 | 1.017 [0.921, 1.129] | 40.82 / 39.82 | 1331.1 / 1367.5 | 1459.3 / 1412.3 | 8 / 8 |
| [pair2.json](pair2.json) | PD | 137.45 / 137.85 | 1.003 [0.912, 1.107] | 40.20 / 39.72 | 1309.4 / 1322.0 | 1453.6 / 1505.6 | 8 / 8 |
| [pair3.json](pair3.json) | PD | 142.62 / 141.23 | 0.990 [0.883, 1.111] | 38.79 / 39.20 | 1226.3 / 1194.9 | 1363.3 / 1402.8 | 8 / 8 |
| [pair4.json](pair4.json) | DP | 141.09 / 126.93 | 0.900 [0.809, 0.989] | 38.94 / 44.53 | 1310.4 / 1305.3 | 1433.3 / 1659.7 | 8 / 8 |

The geometric mean plan/default ratio was **0.976** across four pairs.
P was faster twice. Both extremes, 0.900 and 1.017, occurred with D first.
Three intervals include 1. The fourth pair showed a 10.0% loss, with
slower decoding and a similar median initial wait. These results cannot
establish equivalence. The geometric mean second/first ratio was 0.980. Balancing
launch order cancels a constant position effect in the geometric mean,
but changes in chip temperature or other activity on the laptop could still
affect individual runs. There was no clock lock or controlled cooldown.

## Overload check at sixteen clients

These two pairs are outside the scored workload. I kept the eight-client
plan and changed the offered concurrency. Both pairs used the separate
seed specified in the protocol.

| Data | Order | Output tokens/s D / P | P/D, 95% interval | Mean TPOT D / P | Median TTFT D / P | p99 TTFT D / P | Peak D / P |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [burst1.json](burst1.json) | DP | 173.24 / 120.77 | 0.697 [0.530, 0.835] | 66.66 / 48.86 | 1592.2 / 4833.0 | 2704.7 / 5497.3 | 16 / 8 |
| [burst2.json](burst2.json) | PD | 149.28 / 106.04 | 0.710 [0.553, 0.827] | 77.15 / 55.41 | 1924.6 / 5636.2 | 2717.0 / 6439.2 | 16 / 8 |

P's mean TPOT fell by 26.7% and 28.2%, but median TTFT rose from
1.59 to 4.83 seconds and from 1.92 to 5.64 seconds. The first-token
wait grew by more than three seconds in each comparison. The peak
number of overlapping HTTP streams fell from sixteen to eight.
These observations fit the predeclared explanation that some clients
wait for admission and active streams have less competition. Instrumenting
the scheduler would be necessary to separate queue time from prefill.

Both default and plan rates were lower in the second pair. The repeated
direction under order reversal makes a fixed advantage for the first
server an unlikely explanation for the full gap. There are only two pairs
at this load. We did not test nine to fifteen clients, so the measurements
cannot locate where the slowdown begins.

## What changed between launches?

`D` is the default produced by `bench.baseline_launch`. `P` is the launch
produced by Lamport for eight clients. The only flag difference is
`--max-num-seqs 8` in P. The [configuration probe](engine.json) resolves
256 for D. Both use a 1 GiB KV cache, 2,048 batched tokens, chunked prefill
and prefix caching. At eight clients the workload itself bounds the number
of outstanding requests to eight. At sixteen, the cap can force some to wait.

Each arm starts a fresh local vLLM server. With C closed-loop clients,
Lamport discards the first C requests by index. A slow warm-up can overlap
the measured window. Each arm counts 128 completions of 64 tokens from
512-token synthetic prompts. Both arms receive the same
workload seed at a given load. The rate is 8,192 output tokens divided by
elapsed time from the first timed request to the last completion. This
includes client and server overhead, including prefill. Peak is the maximum
number of concurrently streaming requests measured from first visible text
to HTTP completion, with departures before arrivals at a tie.

Each 95% interval uses the [stock comparison](../../python/lamport/bench.py).
The throughput calculation spreads each request's output over its decode
time, divides the full run into ten equal windows and resamples window
means 2,000 times. Request latency uses a separate request-level bootstrap.
Adjacent windows can be correlated. These intervals say little about
variation across restarts. No pooling across launches and no adjustment
for multiple endpoints. The p99 estimates are sensitive to a handful of
requests per arm.

The [protocol](PROTOCOL.md) fixes the orders, inputs and scoring run.
`DP` means default first and `PD` means plan first. In every published file
`baseline` is the engine default and `plan` sets `--max-num-seqs 8`.
For pair2, pair3 and burst2, I swapped the chronological arms after capture
and recomputed the comparison from unchanged records. These files retain
`launch_order: "PD"`. [Replay](replay.py) verifies the order against the
protocol and recomputes every comparison with D as denominator.
The stock bootstrap seed is zero. Prompt seeds are 21081 at eight clients
and 21082 at sixteen.

## How well did calibration transfer?

The host has no shipped vLLM calibration. I published the
[uncalibrated design](https://github.com/A2ed/lamport/commit/091bbb47dc07950862ff2755cff8e6c03d38c560),
[raw calibration observations](https://github.com/A2ed/lamport/commit/d4e7456c1da5f599cdc8cc9b60ef6806517327f3) and
[frozen launches](https://github.com/A2ed/lamport/commit/4b20fe120f3b55c10edfc23d87893e8a2ea4c8c6)
before the first scored run. One default server served 60 warm-ups and 432
measured requests across twelve configurations. Fitting the bandwidth factor
alone gave 0.1547. This represents the total serving cost through a single
fitted parameter. It cannot be used to infer achieved DRAM bandwidth.

In [fit.json](fit.json) the median absolute TPOT error across twelve
leave-one-run-out predictions falls from 70.5% before calibration to 28.4%.
The p90 absolute error is still 79.4%. The residual changes sign between one
and three clients. This is a limitation of the fit. All twelve folds share
weights, hardware and a server process.

| Clients | Measured TPOT at 80 / 240 / 416 prompt tokens, ms | Signed prediction error on held-out runs, same order |
| ---: | --- | --- |
| 1 | 11.74 / 12.17 / 12.46 | +84.0% / +79.6% / +78.1% |
| 3 | 31.08 / 31.82 / 32.72 | −37.9% / −30.4% / −23.3% |
| 6 | 29.31 / 33.67 / 33.27 | −30.7% / −22.5% / −1.6% |
| 10 | 28.91 / 34.89 / 43.05 | −26.4% / −10.9% / −2.5% |

The [plan](plan.json) predicts 28.49 ms/token and 280.8 output tokens/s for
a fixed decode workload at context 576. HTTP throughput includes scheduling,
prefill and client overhead. The predicted unloaded TTFT assumes a 576-token
prompt. The experiment issues 512-token prompts under load. Treat these as
different quantities. Both launches run on one resident device. Calibrating
a different absolute rate left the actual command-line contrast unchanged.

## Scope

- The hardware file describes 32 GB of shared memory. Both engines get
  the same 1 GiB KV budget. This fit cannot establish maximum capacity.
- The stock adapter identifies vLLM 0.34.0 as its reference. The tested engine
  is vLLM 0.35.0 with vllm-metal 0.35.0. The plan records the planner's
  [default BF16 activation field](../../crates/lamport-core/src/cost/mod.rs#L158).
  The weight, compute and KV settings are FP16. There is no separate activation
  flag in either command. The stored tensors and the vLLM model and KV settings
  were checked. Internal kernel accumulation precision was not measured.
- The single-tier LPDDR fitter is from [#285](https://github.com/inferphysics/lamport/pull/285).
  The only measurement reused is the machine's attained FP16 dense rate.
  The public profile lives inside this experiment, with no change to Lamport's
  default lookup table. See [reproduction](REPRODUCE.md) for the exact commands.
- Synthetic requests test serving. They establish neither model quality nor
  application-level latency. First visible text and stream completion are
  client observations over loopback, including buffering and host scheduling.
  Their overlap cannot identify actual GPU batches.

## Completeness

[Server observations](observations.json) record the UTC time around each
invocation including its file checks. The gap after calibration was 63 s.
Gaps between successive pairs were 39, 8, 10, 16 and 8 s for checking
results and starting the next command. All six attempts completed. None
was repeated. No additional GPU jobs were launched during collection.

I checked the private logs for the MLX GPU, launch flags, 585 grouped KV
blocks, 2,048 batched tokens, successful completion requests and clean
shutdown. All twelve evaluation servers together returned HTTP 200 for
1,664 completions. The 1,536 measured records had the requested lengths
and no errors. The logs include local paths and are excluded. The server
observations summarize log checks. The numeric results can be verified
directly from the [committed raw files](https://github.com/A2ed/lamport/commit/b31a9bd04b8876b017036b1dd29c592dd53a1f35).

OpenAI GPT-6 via Codex implemented and ran this work for A2ed. Local
Muse Glimmer on MLX helped with synthetic test cases and reviewed the
interpretation after collection.
