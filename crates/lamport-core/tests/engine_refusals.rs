//! Engine-specific refusals (`engine::refusals`): the search skips splits an engine refuses
//! when planning for it, and the launch settings report them.

use std::path::{Path, PathBuf};

use lamport_core::cost::search::{SplitSpace, candidates};
use lamport_core::cost::{Inventory, Plan};
use lamport_core::engine::{Engine, refusals};
use lamport_core::model::ModelSpec;

fn inventory(model: &str) -> Inventory {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("models").join(model).join("config.json");
    Inventory::from_spec(&ModelSpec::from_hf_config_path(path).unwrap())
}

fn split(tp: u32, dp: u32, ep: bool) -> Plan {
    Plan {
        tp,
        dp,
        pp: 1,
        expert_parallel: ep,
        ..Plan::default()
    }
}

#[test]
fn gpt_oss_world_size_on_vllm() {
    let inv = inventory("gpt-oss-120b");
    // One engine with DP 7: torch world 7, and 2880 % 7 != 0.
    let r = refusals(&inv, &split(1, 7, true), Engine::Vllm);
    assert_eq!(r.len(), 1, "{r:?}");
    assert!(r[0].contains("2880"), "{r:?}");
    // Seven independent replicas: each engine's world is 1.
    assert_eq!(
        refusals(&inv, &split(1, 7, false), Engine::Vllm),
        Vec::<String>::new()
    );
    // Not a vLLM rule for other models.
    assert_eq!(
        refusals(
            &inventory("qwen3-30b-a3b"),
            &split(1, 7, true),
            Engine::Vllm
        ),
        Vec::<String>::new()
    );
}

#[test]
fn sglang_experts_divide_over_ep() {
    let inv = inventory("gpt-oss-120b");
    assert_eq!(refusals(&inv, &split(1, 7, true), Engine::Sglang).len(), 1);
    assert_eq!(
        refusals(&inv, &split(1, 8, true), Engine::Sglang),
        Vec::<String>::new()
    );
}

#[test]
fn search_for_an_engine_skips_its_refusals() {
    let inv = inventory("gpt-oss-120b");
    let all = candidates(&inv, &Plan::default(), &SplitSpace::new(7), 64);
    assert!(all.iter().any(|p| p.dp == 7 && p.expert_parallel));
    for engine in [Engine::Vllm, Engine::Sglang] {
        let space = SplitSpace {
            engines: vec![engine],
            ..SplitSpace::new(7)
        };
        let legal = candidates(&inv, &Plan::default(), &space, 64);
        assert_ne!(legal.len(), 0);
        for p in &legal {
            assert_eq!(
                refusals(&inv, p, engine),
                Vec::<String>::new(),
                "{engine:?} {p:?}"
            );
        }
    }
}
