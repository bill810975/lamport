//! Explanations (`engine-profiles.md` §8): for every split of a device count, the engine's
//! verdict, the rules a refused split breaks, the nearest legal split, and model counterfactuals.
//! These are the value of a head count or width, below and above the model's, at which the
//! failing rule would hold. Everything comes from the same rule evaluation the search uses.

use serde::Serialize;

use super::{EngineTarget, Override, Profile, Refusal, check_rule, expr};
use crate::cost::{Inventory, Plan};
use crate::model::facts::CheckpointFacts;
use crate::model::sharding::Descriptor;

/// A split: devices = `tp·dp·pp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Split {
    /// Tensor parallelism.
    pub tp: u32,
    /// Data parallelism.
    pub dp: u32,
    /// Pipeline stages.
    pub pp: u32,
    /// Expert parallelism.
    pub ep: bool,
}

impl Split {
    /// Devices the split uses.
    #[must_use]
    pub fn devices(&self) -> u32 {
        self.tp * self.dp * self.pp
    }

    fn plan(&self) -> Plan {
        Plan {
            tp: self.tp,
            dp: self.dp,
            pp: self.pp,
            expert_parallel: self.ep,
            ..Plan::default()
        }
    }

    fn distance(&self, o: &Self) -> (u32, bool, u32) {
        (
            self.tp.abs_diff(o.tp) + self.dp.abs_diff(o.dp) + self.pp.abs_diff(o.pp),
            self.ep != o.ep,
            o.tp,
        )
    }
}

/// A value of one descriptor field at which a failing rule would hold.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Counterfactual {
    /// The rule.
    pub rule: String,
    /// The module it failed on.
    pub module: String,
    /// The field varied: `heads.q`, `heads.kv`, `part` or `in_dim`.
    pub field: String,
    /// The model's value.
    pub value: u64,
    /// The nearest passing value below, if any in `[1, value)`.
    pub below: Option<u64>,
    /// The nearest passing value above, if any in `(value, 4·value]`.
    pub above: Option<u64>,
}

/// One split's verdict for one engine.
#[derive(Clone, Debug, Serialize)]
pub struct Verdict {
    /// The split.
    pub split: Split,
    /// Rules it breaks (empty = legal), one per rule id.
    pub refusals: Vec<RefusalOut>,
    /// The nearest legal split, if refused and one exists nearby.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nearest: Option<Split>,
    /// Model values at which each failing rule would hold.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub counterfactuals: Vec<Counterfactual>,
}

/// A refusal, serialised.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RefusalOut {
    /// Rule id (`hand_coded` for an engine without a profile).
    pub rule: String,
    /// Module it failed on.
    pub module: String,
    /// Source in the engine, or the hand-coded message.
    pub source: String,
}

/// The splits of `n` devices in the search's default space: `tp·dp·pp = n`, `pp` at most the
/// layer count, and an EP variant for MoE models when `tp·dp > 1`.
#[must_use]
pub fn domain(model: &Inventory, n: u32) -> Vec<Split> {
    let moe = model.layers.iter().any(|l| l.moe.is_some());
    let layers = u32::try_from(model.layers.len()).unwrap_or(u32::MAX);
    let mut out = Vec::new();
    for tp in (1..=n).filter(|d| n.is_multiple_of(*d)) {
        let rest = n / tp;
        for dp in (1..=rest).filter(|d| rest.is_multiple_of(*d)) {
            let pp = rest / dp;
            if pp > layers {
                continue;
            }
            out.push(Split {
                tp,
                dp,
                pp,
                ep: false,
            });
            if moe && tp * dp > 1 {
                out.push(Split {
                    tp,
                    dp,
                    pp,
                    ep: true,
                });
            }
        }
    }
    out
}

impl Profile {
    /// Model counterfactuals for one refusal: for each head count or width the failing rule
    /// reads, the nearest values below and above (within `[1, 4·value]`) at which it holds on
    /// that module, all else equal.
    #[must_use]
    pub fn counterfactuals(
        &self,
        descriptors: &[Descriptor],
        facts: &CheckpointFacts,
        plan: &Plan,
        refusal: &Refusal,
    ) -> Vec<Counterfactual> {
        let (cfg, sizes, _) = self.group_sizes(plan);
        let Some(rule) = self.active_rules(facts).find(|r| r.id == refusal.rule) else {
            return Vec::new();
        };
        let Some(&group) = sizes.get(rule.group.as_str()) else {
            return Vec::new();
        };
        let Some(d) = descriptors
            .iter()
            .find(|d| d.module == refusal.module && self.applies(rule, d))
        else {
            return Vec::new();
        };
        let mut names = Vec::new();
        expr::names(&rule.check, &mut names);
        let mut out = Vec::new();
        for field in ["heads.q", "heads.kv", "part", "in_dim"] {
            if !names.iter().any(|n| n == field) {
                continue;
            }
            let value = match field {
                "heads.q" => u64::from(d.heads.q),
                "heads.kv" => u64::from(d.heads.kv),
                "part" => d.parts[0],
                _ => d.in_dim,
            };
            if value == 0 {
                continue;
            }
            let holds = |v: u64| {
                let ov = match field {
                    "heads.q" => Override {
                        heads_q: Some(v),
                        ..Override::default()
                    },
                    "heads.kv" => Override {
                        heads_kv: Some(v),
                        ..Override::default()
                    },
                    "part" => Override {
                        part: Some(v),
                        ..Override::default()
                    },
                    _ => Override {
                        in_dim: Some(v),
                        ..Override::default()
                    },
                };
                check_rule(rule, d, group, &cfg, &ov) == Ok(true)
            };
            out.push(Counterfactual {
                rule: rule.id.clone(),
                module: d.module.clone(),
                field: field.to_owned(),
                value,
                below: (1..value).rev().find(|v| holds(*v)),
                above: (value + 1..=value.saturating_mul(4)).find(|v| holds(*v)),
            });
        }
        out
    }
}

impl EngineTarget {
    fn records(&self, model: &Inventory, plan: &Plan) -> Vec<RefusalOut> {
        let Some(p) = &self.profile else {
            let mut out: Vec<RefusalOut> = model
                .tp_units
                .iter()
                .filter(|u| !u.admits(plan.tp, plan.expert_parallel))
                .map(|u| RefusalOut {
                    rule: "whole_units".to_owned(),
                    module: u.what.to_owned(),
                    source: format!("{} {} don't split over TP {}", u.count, u.what, plan.tp),
                })
                .collect();
            out.extend(
                crate::engine::refusals(model, plan, self.engine)
                    .into_iter()
                    .map(|m| RefusalOut {
                        rule: "hand_coded".to_owned(),
                        module: String::new(),
                        source: m,
                    }),
            );
            return out;
        };
        let mut seen = std::collections::BTreeSet::new();
        p.refusals(&self.descriptors, &self.facts, plan)
            .into_iter()
            .filter(|r| seen.insert(r.rule.clone()))
            .map(|r| RefusalOut {
                rule: r.rule,
                module: r.module,
                source: r.source,
            })
            .collect()
    }

    /// Every split of `n` devices with this engine's verdict, the nearest legal split for each
    /// refused one (same device count first, then up to `n` devices either side), and model
    /// counterfactuals. O(splits × rules × descriptors), plus the outward search.
    #[must_use]
    pub fn explain(&self, model: &Inventory, n: u32) -> Vec<Verdict> {
        let verdicts: Vec<(Split, Vec<RefusalOut>)> = domain(model, n)
            .into_iter()
            .map(|s| (s, self.records(model, &s.plan())))
            .collect();
        let legal_at = |m: u32| -> Vec<Split> {
            domain(model, m)
                .into_iter()
                .filter(|s| self.records(model, &s.plan()).is_empty())
                .collect()
        };
        let here: Vec<Split> = verdicts
            .iter()
            .filter(|v| v.1.is_empty())
            .map(|v| v.0)
            .collect();
        let mut around: Option<Vec<Split>> = None;
        verdicts
            .iter()
            .map(|(split, refusals)| {
                let mut nearest = None;
                let mut counterfactuals = Vec::new();
                if !refusals.is_empty() {
                    nearest = here.iter().min_by_key(|o| split.distance(o)).copied();
                    if nearest.is_none() {
                        let pool = around.get_or_insert_with(|| {
                            (1..=n)
                                .flat_map(|k| [n.checked_sub(k), Some(n + k)])
                                .flatten()
                                .filter(|m| *m >= 1)
                                .map(&legal_at)
                                .find(|l| !l.is_empty())
                                .unwrap_or_default()
                        });
                        nearest = pool.iter().min_by_key(|o| split.distance(o)).copied();
                    }
                    if let Some(p) = &self.profile {
                        let plan = split.plan();
                        let mut seen = std::collections::BTreeSet::new();
                        for r in p.refusals(&self.descriptors, &self.facts, &plan) {
                            if seen.insert((r.rule.clone(), r.module.clone())) {
                                counterfactuals.extend(p.counterfactuals(
                                    &self.descriptors,
                                    &self.facts,
                                    &plan,
                                    &r,
                                ));
                            }
                        }
                        // The same rule on two modules of equal width (embedding, LM head).
                        counterfactuals.dedup_by(|a, b| {
                            (&a.rule, &a.field, a.value) == (&b.rule, &b.field, b.value)
                        });
                    }
                }
                Verdict {
                    split: *split,
                    refusals: refusals.clone(),
                    nearest,
                    counterfactuals,
                }
            })
            .collect()
    }
}
