//! DeepSeek-V4 bookkeeping that is not a weight of the transformer blocks: the Manifold-Constrained
//! Hyper-Connection (mHC) vectors that `Block` and `Transformer` carry beside every layer.
//!
//! The checkpoint's `inference/model.py` builds them as parameters: `hc_attn_fn` / `hc_ffn_fn`
//! (`mix_hc × hc_mult · hidden`, F32), `hc_attn_base` / `hc_ffn_base` (`mix_hc`), `hc_attn_scale` /
//! `hc_ffn_scale` (3 each), and a `hc_head_fn` / base / scale for the prediction head and each MTP
//! layer. The hash layers' `tid2eid` routing tables form their own lookup-table class, and the FP4
//! experts' block scales are storage scales reconciled against the checkpoint like DeepSeek-V3's
//! FP8 scales. None changes the FLOPs or KV cache of a plan.

use super::hf::HfConfig;

/// Elements the inference code holds as parameters beyond what `ModelSpec` counts: the mHC
/// vectors, `(main model + head, MTP layers)`.
pub(crate) fn extras(c: &HfConfig) -> (u64, u64) {
    let layers = u64::from(c.num_hidden_layers.unwrap_or(0));
    let mtp = u64::from(c.num_nextn_predict_layers.unwrap_or(0));
    let hc = u64::from(c.hc_mult.unwrap_or(0));
    let hidden = u64::from(c.hidden_size.unwrap_or(0));
    if hc == 0 {
        return (0, 0);
    }
    let mix = (2 + hc) * hc;
    let hcd = hc * hidden;
    // Per block: hc_attn_fn/hc_ffn_fn (mix × hcd), their bases (mix each) and scales (3 each).
    let block = 2 * mix * hcd + 2 * mix + 6;
    // One head: hc_head_fn (hc_mult × hcd), base (hc_mult) and scale (1).
    let head = hc * hcd + hc + 1;
    let main = layers * block + head;
    let mtp_params = mtp * (block + head);
    (main, mtp_params)
}
