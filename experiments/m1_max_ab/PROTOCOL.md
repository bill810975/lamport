# When does the sequence cap change service on Metal?

This fixes my design for [Challenge 1](https://github.com/inferphysics/lamport/issues/32)
before collecting either the fit or test data. Lamport revision
`6b46c52ae59b29981b190743ce00e7a1ad6d7cb0`. No changes to the planner,
engine adapter, benchmark or scorer.

## Prediction and check of the mechanism

The uncalibrated plan for eight clients adds just `--max-num-seqs 8` to the
flags in the stock baseline. On this installation vLLM resolves the default
to 256. Both use chunked prefill, 2,048 batched tokens and prefix caching
(see `engine.py` and `engine.json`). Eight closed-loop clients can supply at
most eight outstanding requests. I expect little benefit from the admission
limit here. The cap might still affect allocation or kernel selection.

I will also run a separate **overload diagnostic**. Give the exact same two
launches sixteen clients. If the cap binds, requests may spend longer waiting
for their first token while admitted streams decode in smaller batches.
Check the tradeoff between output rate, time to first token (TTFT) and time
per subsequent token (TPOT). Measure peak overlap of the HTTP streams between
first visible text and completion. This client-side proxy can include buffering
and is only a check on the proposed explanation. The diagnostic is outside
the planned load. It has no part in scoring or selecting a configuration.

## Inputs

- One 24-core M1 Max GPU, 32 GB shared memory, AC, macOS 27.0.1 build 26A434.
  Lamport has no detector profile or shipped public vLLM fit for this device.
  `machines/m1-max-24.yaml` cites the hardware sources including my earlier
  dense FP16 probe. No decode observations or fitted parameters from #285.
- [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
  The normal Metal MLX-LM loader reads the checkpoint directly. To remove
  ambiguity about its stored precision, `prepare.py` casts all 310 BF16
  tensors offline and checks the FP16 round trip. Local safetensors SHA-256
  `5933ddc591bfc403fe294f8345684a5c8db1301684aa8712db89582858880610`.
  Both arms use this file, the original tokenizer/config, explicit FP16 and
  FP16 KV. No quantization or remote code.
- vLLM 0.35.0+cpu is the macOS core wheel. vllm-metal 0.35.0 runs the model
  on the GPU with MLX 0.32.5. One server at a time, loopback only, port
  18763, 1 GiB explicit KV cache budget on both arms. No other deliberate
  GPU workloads. The machine is a working laptop, with no clock lock.
- Compatibility probes used 32 input and 6 output tokens with two clients.
  Each launch completed all three counted requests on both the source and
  FP16 copy. These probes supply no fit or test data.

## Calibration and launch freeze

Run one fresh default server. Measure the cross product of concurrency
1, 3, 6, 10 with prompts of 80, 240, 416 tokens, in that initial nesting order
shuffled by Python 3.12 `random.Random(21012)`. Each cell has 48 generated
tokens, C warm-ups, max(24, 6C) measured requests and seed 21300 plus its
zero-based position in the shuffled order. Use stock `bench.measure` and
save all twelve sets of records. Validate each cell before fitting.

Fit only `bw` using `lamport calibrate public --held-out` on the twelve mean
TPOTs. Report leave-one-run-out error. These folds all share one process
and model. The effective factor absorbs serving costs and does not measure
physical bandwidth. Only the fitting step uses
[the single-LPDDR-aware fitter from #285](https://github.com/A2ed/lamport/tree/cba03668774cec745f3a32f0ccf0ef68eb7fb3fd).
The base version rejects the only weight tier on this device. Keep this fit
inside the experiment. Resolve it with `--calibration public` on the base
planner. Freeze plan, launch, baseline and fit before the first comparison.
Use concurrency 8, context 576 (the full sequence budget), maximum length
1,024. Stop if the launch contrast differs from the one described above.

## Comparisons and stopping rule

D denotes the stock default. P denotes the calibrated plan. Each row uses
two fresh processes in the specified order. Every request has 512 input and
64 output tokens, temperature zero and fixed output length. Use C warm-ups
and 128 measured requests per arm. Keep the same prompt seed across restarts
at each load. Every row uses the unmodified `lamport bench ab` CLI.

| File | C | Order | Seed | Role |
| --- | ---: | --- | ---: | --- |
| ab.json | 8 | DP | 21081 | Sole official score |
| pair2.json | 8 | PD | 21081 | Restart |
| pair3.json | 8 | PD | 21081 | Restart |
| pair4.json | 8 | DP | 21081 | Restart |
| burst1.json | 16 | DP | 21082 | Overload diagnostic |
| burst2.json | 16 | PD | 21082 | Overload diagnostic |

Complete these six pairs in order regardless of result. Keep every completed
pair. Halt on a failed process, interruption, wrong launch, incomplete output,
nonfinite time or scoring warning. Document any such attempt before repeating
the affected unit. No replacement for slow runs. Record any pauses between
pairs. Never merge samples across loads or select a faster restart.

## Replay and interpretation

1. Run the official scorer on `ab.json` unchanged. Require exact launch,
   request counts and lengths, ordered timestamps, recomputed summaries and
   native comparisons for every file. On PD rows `baseline` in the raw JSON
   means P, the first process. Re-run `bench.compare(D, P)` from the original
   records for a common orientation. Stock `bench.ab` uses comparison seed
   zero independently of the prompt seed.
2. Report each plan/default output rate ratio and its stock 95% interval,
   mean TPOT and median and p99 TTFT. Cross-check output rate against total
   generated tokens divided by elapsed measured wall time. The stock
   bootstrap resamples within a run. It cannot measure process-to-process
   variation or guarantee independence of concurrent requests.
3. At C = 8 report geometric means of P/D and second/first, the range of
   P/D and the count above one. Equal numbers of both orders balance a
   constant multiplicative launch-position effect. Four restarts cannot rule
   out carryover or nonlinear drift. At C = 16 report both pairs separately.
   No inference of equivalence from an interval crossing one. No pooling of
   requests for confidence intervals and no claims about quality, other
   chips, other models or other arrival processes.

OpenAI GPT-6 via Codex implements and runs this experiment for A2ed.
Local Muse Glimmer on MLX assisted with synthetic order-effect test cases.
