# Engine profiles and split legality

Version 1 (draft for review), 2026-12-16. Implements phase 0 of [decision 0014](../decisions/0014-model-side-analysis.md). Replaces the version 0 draft after a design review. That review was a source read of vLLM v0.34.0 (`62d4bc3c`) and SGLang v1.0.0 (`168f85b3`); neither engine was run.

## 1. Problem

Lamport plans splits that engines refuse, and it can't say which rule a split breaks.

- **Before [#165](https://github.com/inferphysics/lamport/pull/165)**, `candidates()` checked only layer 0's KV heads.
  - Across 1–64 devices, 25 of 29 shipped models were admitted at TP values vLLM refuses.
  - `lamport plan --model models/qwen3.5-27b --devices 3 --engine vllm` returned TP3, marked realisable.
  - #165 checks heads and intermediate sizes on every layer group. It is step R0 of the rollout (§12).
- **Engine-version rules are still missing:**
  - vision towers under TP;
  - FP8 block shapes (DeepSeek-V3 and Kimi-K2 at TP32/64);
  - gpt-oss's `intermediate % (tp·pp·dp)`;
  - MoE checks: TP above the expert count, SGLang's `experts % ep`;
  - SGLang's node-count rule.
  These depend on the engine, its version, the checkpoint and launch flags, not on the model alone.
- **The same Lamport split means different groups on different engines.**
  - SGLang shards dense MLPs over the full `tp·dp` group, and picks the embedding and LM-head groups per model file (`models/deepseek_v2.py:2766`, `models/llama.py:441`).
  - Without EP, vLLM flattens MoE TP across DP (`fused_moe/config.py:1235`).
  - A per-engine group map with fixed formulas can't express this.
- **Rules drift fast.** vLLM shipped about 20 minor releases in 2026. Every line cited in version 0 had moved by v0.35.0, eight days after the pin.

## 2. Goals

1. **Exact legality per target.** A plan for an engine never uses a split that engine refuses at its pinned version, given the plan's formats and launch flags.
2. **Sourced, explained refusals.** Every refusal names its rule, its source and the failing quantity. It also names the nearest legal alternative: another split, a launch flag, or a model change.
3. **Rules on primitives, not models.** A new model built from known layer types needs no new rules. Per-architecture overrides are the exception, and each is sourced.
4. **Search stays exact.** The result equals full enumeration over the legal set (trust check D).
5. **One evaluator in the product.** The Rust evaluator is exposed to Python through `lamport._core`. A separate Python evaluator exists only as a test oracle.
6. **Drift is mechanical.** An engine bump shows only what changed upstream, and each rule records how it was verified.

**Non-goals for this phase:**
- costing padding, beyond carrying #154's MXFP4 alignment as an effect;
- context parallelism (vLLM DCP/PCP);
- speculative-decoding TP.

## 3. Overview

```text
 HF config ──► ModelSpec ──► Inventory + sharding descriptors (per tensor: primitive, dims, quant)
                         └─► CheckpointFacts (architecture, quantization, vision tower, tying)
                                                │
 Lamport split (tp, dp, pp, ep, G, R) ──► launch mapping (shared with EngineLaunch) ──► EngineConfig
                                                │                                       (+ knobs)
 engines/<engine>/<version>.yaml ──► groups(EngineConfig, knobs) ──► group size per primitive class
                                                │
                    constraints over (descriptors × group sizes × facts) ──► verdict + failing atoms
                                                │
           LegalTable(model, target, options) ──► candidates ∩ legal ──► bound / prune / MILP
                                                └► explain · nearest legal · knobs · co-design
```

- **One mapping.** The function that turns a Lamport split into engine arguments (`EngineLaunch::build`) also produces the `EngineConfig` that legality is evaluated on. They can't disagree.

## 4. Model side: sharding descriptors and checkpoint facts

- **Sharding descriptors** (decision 0014, phase 3, brought forward). Each tensor of each layer group carries a descriptor:
  - its primitive: `column`, `merged_column`, `row`, `qkv`, `vocab`, `fused_moe`, `gdn`, `vision_attn`, `vision_mlp` or `replicated`;
  - the dimensions the primitive shards, such as heads, KV heads, output width or intermediate;
  - its quantization: format and block shape.
  - Byte counts and golden vectors must not change. Descriptors add information; they don't replace `Shard`.
- **`CheckpointFacts`** sit beside the inventory, computed in `hf.rs`:
  - `architectures[0]`;
  - quantization method and block shape;
  - the vision tower's heads and widths;
  - tied embeddings;
  - vocabulary size.
  They are hashed into provenance. They are a separate type so that the inventory stays the cost model's input and the facts stay legality's input.
- **What #165 already does.** `Inventory::tp_units` is the descriptors' first, engine-neutral slice: heads and intermediates must split into whole units. It stays as the `ideal` target's rule set (§5).

## 5. Targets

- **Target ids:** `vllm@0.35.0[:cuda|rocm|cpu]`, `sglang@1.0.0[:…]`, `hal:<vendor>@<version>`, and `ideal`.
- **Defaults:**
  - With `--engine X`, the target is the newest embedded profile for X.
  - With several `--engine` flags, the split must be legal on all of them, and the plan lists each verdict.
  - A HAL machine file targets its HAL profile.
  - A GPU machine with no `--engine` defaults to vLLM's newest profile, with a one-line notice.
  - `--target ideal` opts out of engine rules.
  - The target is not read from machine files: they describe hardware, and adding a field would break `machine-v1`.
- **`ideal`** keeps only whole-unit head and intermediate shardability (#165), and its plans are labelled "not engine-checked". It replaces version 0's "physics", which wrongly included vLLM-style replication rules. It is for pre-silicon sizing, where a stack could pad.

## 6. Profile file (`engine-profile-v1`)

- **One file per (engine, version), with platform as a dimension.** Over 95% of rules are shared across platforms, so per-platform files would mostly duplicate them. The files are generated at each bump and reviewed as diffs, with no inheritance between them.
- **Location:** `engines/<engine>/<version>.yaml`, embedded with `include_str!`.
- **Format rules:** the same strictness as machine files (strict fields, no anchors or tags, 1 MiB cap). A JSON Schema is generated at `schemas/engine-profile-v1.json`.

```yaml
schema: engine-profile-v1
engine: vllm
version: "0.35.0"
commit: <sha>
platforms: [cuda, rocm, cpu]

groups:                       # EngineConfig (+ knobs) → group size per primitive class
  attn: tp
  dense: tp
  moe_tp: "ep ? 1 : tp*dp"    # fused_moe/config.py: TP flattened across DP without EP
  moe_ep: "ep ? tp*dp : 1"
  vocab: tp
  vision: "knob.mm_encoder_tp_mode == 'data' || !knob.mm_tower ? 1 : tp"
  world: "tp*pp*dp"

primitives:                   # constraints on sharding primitives, model-independent
  - id: column.out
    on: {primitive: column}
    atom: {divides: [group, dim]}
    source: {file: vllm/model_executor/layers/linear.py, symbol: ColumnParallelLinear.__init__,
             cond: "divide(output_size, self.tp_size)"}
  - id: qkv.kv
    on: {primitive: qkv}
    atom: {divides_or_multiple: [group, kv_heads]}
    source: {…}
  - id: vocab.shard
    on: {primitive: vocab}
    atom: {divides: [group, "ceil(dim, 64)"]}
    source: {…}
  - id: fp8.moe
    on: {primitive: fused_moe, quant: fp8_block}
    cases:
      - {when: {divides: [quant.block_n, "dim / group"]}, effect: exact}
      - {when: {ge: ["gcd(quant.block_n, dim / group, hidden)", 32]},
         effect: approximation, requires_backend: [triton]}
      - {effect: refuse}
    source: {…}
  - id: gdn.k_heads
    on: {primitive: gdn}
    atom: {divides: [group, k_heads]}
    effect: refuse_unchecked   # engine floor-divides; wrong shapes, not a refusal
    reason: "qwen_gdn_linear_attn.py floor-divides num_k_heads by tp without a check"
    source: {…}

architectures:                # sourced overrides only
  GptOssForCausalLM:
    extra: [{id: gpt_oss.world, atom: {divides: [world, moe_intermediate]}, source: {…}}]
  Qwen3MoeForCausalLM:
    extra: [{id: qwen3_moe.tp_le_experts, atom: {le: [attn, experts]}, source: {…}}]

knobs:                        # launch flags that change legality, searchable
  mm_encoder_tp_mode: {flag: --mm-encoder-tp-mode, values: [weights, data],
                       supported: [Qwen3VLForConditionalGeneration, Llama4ForConditionalGeneration]}
  mm_tower: {flag: --limit-mm-per-prompt, values: [on, off]}   # off: text-only, tower skipped

verification:
  - {rule: column.out, level: oracle-cpu, date: 2026-12-20, by: inferphysics}
```

- **Sources are structural.** Each source cites `file`, the enclosing `symbol` and a normalised `cond`. A lockfile (§10) records the file hash, the condition's AST hash and an informational line number.
- **Atoms:** `divides`, `divides_or_multiple`, `le`, `ge`, `in`, `all`, `any`, `cases`.
- **Arithmetic:** checked `u64`, with `+ - * /` (exact division), `ceil(x, m)`, `gcd`, `lcm` and `?:`.
  - Limits: at most 256 nodes and depth 16 per expression.
  - Overflow, an inexact division or an unknown name fails closed, as a refusal with the reason.
- **Effects:**
  - `exact`;
  - `refuse`;
  - `refuse_unchecked`, which needs a `reason`;
  - `approximation`, with an optional cost hook. #154's MXFP4 expert alignment moves here as a `pad` hook, with the same numbers;
  - `knob_required`.
- **Unknown primitives fail closed.** A descriptor whose primitive has no rule in the target profile is refused with "no rule coverage for `<primitive>` on `<target>`". It is never silently allowed.

## 7. Evaluation and search

1. Build descriptors and facts once per model.
2. For each split `s` in the space and each knob setting, compute `c = launch(s, engine)` and `g = groups(c, knobs)`.
3. The verdict is the conjunction of the primitive atoms over the descriptors, plus any architecture extras. Results are memoised on the full input vector: groups, knobs, formats and quantization. Memoising on `(tp, dp, pp, ep)` alone misses formats, LoRA, the node count, redundant experts and the prefill/decode role.
4. The output is a `LegalTable`: for each split, its verdict, failing atoms and the knob values that make it legal.
5. The search runs on `candidates ∩ legal`. The full-enumeration reference uses the same table, so trust check D holds by construction.
   - Filtering before bound-sorting keeps pruning exact, because bounds are per candidate.
   - The TTFT limit and the tie band apply unchanged to the legal set.
   - `Stages::Exact` and rebalanced stages are unaffected by the rules swept so far. No rule depends on per-stage layer counts, but this is not yet verified for hybrid and MTP models under PP.
6. **Knobs as a search dimension.** When a split is legal only with a knob set, the planner may choose that knob. The knob's cost effect is charged, for example a vision encoder replicated in data mode, and the launch carries the flag.
7. **Cost of evaluation.** At most a few thousand splits at 1024 devices, times tens of atoms over a handful of distinct layer groups: microseconds against one MILP. No SMT solver: every rule found is a divisibility, bound, gcd threshold or boolean over small integers, so exact enumeration is cheaper and needs no C++ dependency.

## 8. Explanations, counterfactuals, co-design

The same evaluator answers four questions:

- **Why refused:** the failing atoms, each with its source. Example: `TP16 refused on vllm@0.35.0: 24 query heads not divisible by 16 (Attention.__init__, divide(total_num_heads, tp))`.
- **Nearest legal split:** first at the same device count, then at ± devices. Ranked by L1 distance over `(tp, dp, pp)`, then by the cost bound.
- **Knob fix:** re-evaluate under each knob value. Example: "legal with `--mm-encoder-tp-mode data`".
- **Model counterfactual:** the nearest value of a fact that satisfies every atom, found by enumeration over `[x, 4x]` and printed in closed form. Example: "40 → 48 query heads makes TP16 legal".
- **Co-design** (`--codesign 6,12,24`): for the TP values a vendor targets and a set of engines, enumerate each fact over a bounded range and compress the result to residue classes. Example: "query heads ≡ 0 mod 24; KV heads ∈ {1, 2, 3, 4, 6, 8, 12, 24} or a multiple of 24".

The CLI is `lamport legal --model M --devices N [--engine …] [--explain] [--nearest] [--codesign …]`, with a table on stdout and JSON under `legality-v1`.

## 9. Plan IR and launch

- **One record per target**, replacing the separate `realisable` map with `{placement, split, rules, profile_id, profile_sha256, verification_level}`, plus a top-level `target`. This is an additive minor version of the plan IR.
- **`EngineLaunch`** reads `verified_against`, approximations and knob flags from the profile instead of the `VLLM_VERIFIED`/`SGLANG_VERIFIED` constants and hand-written notes.
- **vLLM pipeline micro-batches.** vLLM has no flag for them, so a plan with `G ≠ pp` under vLLM becomes a costed approximation, not a silent difference.
- **Legality matrix.** At each bump, a generated matrix (models × TP × engines, with rule ids) is published in the docs. It is the regression record and vendor material in one.

## 10. Verification

1. **Structural anchor check** (default CI, offline). `engines/<engine>/<version>.lock.json` holds, per rule:
   - the file's sha256 at the commit;
   - the enclosing qualname;
   - the normalised condition's AST hash;
   - the informational line.

   No upstream source is stored in the repository: no NOTICE handling, no bloat.
2. **Bump tool** (`tools/profile_bump.py`, outside the planner, so planning stays offline).
   - Fetch the new tree into a user cache, and parse it with `ast`, never importing it.
   - Walk the call graph from each shipped architecture's constructors and the `verify_*` functions.
   - Collect every `divide()`, `assert`, `%`, comparison and `//` whose operands involve a parallel-size name.
   - Diff that site set against the previous version, and refresh lines and hashes automatically.
   - New or changed sites must be reviewed: each is either covered by a rule or waived with a reason. Otherwise the bump fails.

   A text grep is too noisy (hundreds of `raise` sites) and too blind: it misses floor divisions and interface checks.
3. **CPU oracle** (optional extra; nightly and on bumps; ubuntu-24.04; the pinned CPU wheel, hash-locked).
   - For every shipped model, every split of 1–64 devices and every knob value:
     - run `ModelConfig.verify_with_parallel_config` and the `ParallelConfig` checks on the real config;
     - build the model on the meta device, with stub TP/PP/DP/EP coordinators and a fake torch process group of the full world size.
   - It reads configs and preprocessor files locally, with no network access, and never runs under `python -O`, which strips the asserts behind `divide()`.
   - Exact agreement with the profile, or a written waiver per difference.
4. **GPU oracle** (periodic). The same harness on one CUDA GPU covers what the CPU wheel can't reach: platform-dispatched NVIDIA model code (Qwen3.5, DeepSeek-V3.2) and CUDA FP8 backends. One GPU is enough, since the harness fakes the group sizes.
5. **Verification levels.** Each rule records `oracle-gpu`, `oracle-cpu` or `anchor`, and plans state the weakest level they used. A profile reaches v1.0 only after a GPU-oracle run.

## 11. Security

- **User profiles** (`--engine-profile PATH`):
  - can't run code under the closed DSL;
  - follow machine-file parsing rules and the expression limits of §6;
  - get a `user:` namespace so they can't shadow embedded ids;
  - have their sha256 recorded in the plan.
- **`lamport serve`** refuses plans built on unverified user profiles without `--allow-unverified-profile`.
- **Profile text** that reaches `approximations` never enters argv, and control characters are stripped.
- **The oracle** executes engine code. It runs in an isolated CI job, with hash-pinned wheels and no secrets.

## 12. Rollout

| Step | Work | Gate |
|---|---|---|
| R0 | Heads and intermediates on every layer group, plus vLLM's padded vocabulary ([#165](https://github.com/inferphysics/lamport/pull/165)) | The Qwen3.5-27B TP3 repro returns a legal split; known refusals tested for all shipped models on 1–64 devices |
| R1 | Sharding descriptors and `CheckpointFacts` | Byte counts, golden vectors and plans unchanged |
| R2 | Evaluator (Rust, exposed through `_core`), the `vllm@0.35.0` profile, `LegalTable` and search integration | Equals the review's independent re-implementation on every case; trust check D over the legal set; exhaustive tests for 1–128 devices and composite counts to 1024 |
| R3 | `lamport legal`, explanations, knobs as a search dimension, per-target Plan IR record | Every refusal has a source and a nearest legal alternative |
| R4 | `sglang@1.0.0` profile with per-architecture group overrides | Anchor delta reviewed; CPU oracle where it runs |
| R5 | CPU oracle in CI; then a periodic GPU oracle | Zero unexplained disagreements |
| R6 | HAL profiles replacing free-text `vendor_rules`; co-design query; published matrix | Vendor review of each profile |

## 13. Known unknowns

- Every rule above comes from reading source. Neither engine has been run against the profile yet; R5 closes that.
- It's unverified that meta-device construction with stub coordinators works for every shipped architecture on the CPU wheel.
- It's unknown whether backend selection lets the CPU oracle reach the FP8 checks at all.
- The Qwen3.5 key-head floor division has an unknown failure mode: a crash in vLLM's start-up profiling run, or wrong output at run time.
- Not yet swept:
  - SGLang's FP8 block rules, its GDN rules beyond value heads, and LoRA or speculative decoding under attention DP;
  - vLLM's gpt-oss MXFP4 intermediate padding and the ROCm aiter paths;
  - stage-dependent rules for hybrid and MTP models under PP.
