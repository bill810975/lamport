# Engine profiles

One file per engine version: the tensor-parallel legality rules of that version, as data
(`engine-profile-v1`; design in [`docs/design/engine-profiles.md`](../docs/design/engine-profiles.md)).
They are embedded in the binary (`crates/lamport-core/src/profile`), so legality needs no file I/O.

Each rule is a constraint on a sharding primitive (QKV, column, row, fused MoE, linear attention,
Mamba-2, vocabulary, vision), written in a closed expression language and checked when the profile
loads. Each rule cites the file, the enclosing symbol and the condition in the engine's source.

| File | Engine | Commit | Verified |
|---|---|---|---|
| `vllm/0.34.0.yaml` | vLLM 0.34.0 | `62d4bc3c` | source read; matches `tests/fixtures/legality/vllm-0.34.0.json` exactly (1–64 devices, every shipped model) |

Adding a version: copy the previous file, update `version`, `applies_to` and `commit`, and change
only the rules whose source changed.
