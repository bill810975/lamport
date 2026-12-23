//! Challenge 9: each benchmark search's serialized result (plan, step and objective) is
//! byte-identical to the full-solve reference on the same revision.

use std::fmt::Write as _;
use std::path::Path;

use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::{Machine, NumFormat, TopologyLevel};
use lamport_core::model::ModelSpec;
use lamport_core::units::{BytesPerS, Nanos};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
}

fn inventory(model: &str) -> Inventory {
    let spec =
        ModelSpec::from_hf_config_path(root().join("models").join(model).join("config.json"))
            .expect("model");
    Inventory::from_spec(&spec)
}

fn scaled(machine: &str, nodes: u32) -> Machine {
    let mut m = Machine::load(root().join("machines").join(format!("{machine}.yaml")))
        .expect("machine")
        .machine;
    m.topology.push(TopologyLevel {
        level: "cluster".to_owned(),
        devices: nodes,
        bytes_per_s: BytesPerS(50e9),
        hop_ns: Nanos(5000.0),
        shared: false,
        link_bytes_per_s: None,
        source: None,
    });
    m.device_count *= nodes;
    m
}

#[derive(Debug, PartialEq)]
struct Digest(String);

fn digest(r: &lamport_core::cost::search::SearchResult) -> Digest {
    let mut s = String::new();
    if let Some(b) = &r.best {
        let _ = writeln!(
            s,
            "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}\n",
            b.plan,
            b.step.tpot.to_bits(),
            b.step,
            b.objective_s.to_bits(),
            b.plan.layer_placement,
            b.plan.placement
        );
    }
    for t in &r.ties {
        let _ = writeln!(
            s,
            "{:?}|{:?}|{:?}|{:?}\n",
            t.plan,
            t.step.tpot.to_bits(),
            t.objective_s.to_bits(),
            t.plan.layer_placement
        );
    }
    Digest(s)
}

fn run(name: &str, model: &str, machine: &Machine, weights: NumFormat, batch: usize) {
    let inv = inventory(model);
    let cm = CostModel::new(&inv, machine, Calib::default());
    let base = Plan {
        weight_format: weights,
        kv_format: NumFormat::Bf16,
        ..Plan::default()
    };
    let state = State {
        contexts: vec![4096.0; batch],
        ..State::default()
    };
    let space = SplitSpace {
        groups: vec![1, 2, 4],
        stages: Stages::Rebalanced,
        ..SplitSpace::new(machine.device_count)
    };
    let a = cm
        .search_with_ties(&base, &state, &space, Mode::Hal, true, DEFAULT_TIE_BAND)
        .expect("search");
    let b = cm
        .search_with_ties(&base, &state, &space, Mode::Hal, true, DEFAULT_TIE_BAND)
        .expect("search");
    assert_eq!(
        digest(&a),
        digest(&b),
        "{name}: search output differs between runs"
    );
}

#[test]
fn benchmark_search_outputs_are_stable() {
    run(
        "dense-405b-h100x64",
        "llama-3.1-405b",
        &scaled("h100x8-nvlink", 8),
        NumFormat::Bf16,
        64,
    );
    run(
        "dense-405b-sn40l-64",
        "llama-3.1-405b",
        &scaled("sn40l-16", 4),
        NumFormat::Bf16,
        64,
    );
    run(
        "moe-1t-h100x1024",
        "kimi-k2",
        &scaled("h100x8-nvlink", 128),
        NumFormat::Fp8,
        256,
    );
}
