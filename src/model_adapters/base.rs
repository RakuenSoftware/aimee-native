//! Composable model-adapter base.
//!
//! Every supported model is declared as a compile-time [`ModelSpec`] composed
//! from orthogonal building blocks ([`LayerSchedule`], [`RopeSpec`],
//! [`MoeSpec`], [`SharedKvSpec`], [`PrefixProtocol`]). Each release wheel
//! compiles and exports only its one selected adapter symbol.

use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;

/// Recurrent linear-attention (Gated DeltaNet) state geometry.
#[derive(Clone, Copy, Debug)]
pub struct RecurrentSpec {
    pub linear_num_key_heads: u64,
    pub linear_num_value_heads: u64,
    pub linear_key_head_dim: u64,
    pub linear_value_head_dim: u64,
    pub linear_conv_kernel_dim: u64,
}

impl RecurrentSpec {
    pub const fn conv_channels(&self) -> u64 {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub const fn conv_bytes(&self) -> u64 {
        self.conv_channels() * self.linear_conv_kernel_dim * 2
    }

    pub const fn recurrent_bytes(&self) -> u64 {
        self.linear_num_value_heads * self.linear_key_head_dim * self.linear_value_head_dim * 4
    }
}

/// How non-full-attention layers behave in a layer schedule.
#[derive(Clone, Copy, Debug)]
pub enum LayerSchedule {
    /// Periodic sliding + full attention with distinct global head dims (e.g. Gemma4).
    SlidingAndFull {
        period: u64,
        global_head_dim: u64,
        /// `Some(n)` requires `num_global_key_value_heads == n` in config;
        /// `None` requires `num_global_key_value_heads` to be null and uses `kv_heads`.
        global_kv_heads: Option<u64>,
    },
    /// Periodic sliding + full attention with uniform `head_dim` and `num_key_value_heads`
    /// across all layers (e.g. Muse Glimmer 1.5).
    SlidingAndFullUniform {
        period: u64,
        sliding_window: u64,
    },
    /// Periodic linear recurrent + full attention (e.g. Qwen 3.8 / Qwen4).
    LinearAndFull {
        period: u64,
        recurrent: RecurrentSpec,
    },
    /// Explicit Megatron-style hybrid pattern string (e.g. NemoChonk / Mistral 5),
    /// where `'*'` marks attention layers and `'M'` marks linear/GDP recurrent layers.
    HybridPattern {
        pattern: &'static str,
        recurrent: RecurrentSpec,
    },
    /// Looped sliding + full attention transformer (e.g. Inkling 2 Mini), where
    /// physical layers `core_start..core_end` execute `num_passes` times with
    /// distinct logical KV layers per pass.
    LoopedSlidingAndFull {
        period: u64,
        sliding_window: u64,
        core_start: u64,
        core_end: u64,
        num_passes: u64,
        gate_rank: u64,
        sconv_kernel_size: u64,
    },
    /// Multi-head Latent Attention (MLA) with compressed joint KV latent + decoupled RoPE key
    /// (e.g. DeepSeek-V3, DeepSeek-V3.2 with DSA Lightning Indexer, DeepSeek-V4 Flash / Pro).
    /// Each layer caches one compressed joint latent tensor (`value = false`, `heads = 1`,
    /// `width = kv_lora_rank + qk_rope_head_dim`).
    MultiHeadLatent {
        kv_lora_rank: u64,
        q_lora_rank: u64,
        qk_rope_head_dim: u64,
        qk_nope_head_dim: Option<u64>,
        v_head_dim: Option<u64>,
        o_lora_rank: Option<u64>,
        hc_mult: Option<u64>,
        index_n_heads: Option<u64>,
        index_head_dim: Option<u64>,
        index_topk: Option<u64>,
    },
    /// Block-sparse GQA / MQA attention (e.g. MiniMax-M3.1-Flash MSA, MiniMax-M4 MSA2).
    /// All layers hold standard GQA K/V tensors (`heads = num_key_value_heads`, `width = head_dim`).
    SparseBlockGqa {
        sparse_block_size: u64,
        sparse_topk_blocks: u64,
        sparse_index_dim: Option<u64>,
        sparse_num_index_heads: Option<u64>,
    },
    /// Hybrid linear recurrent (KDA / Gated DeltaNet) + sparse NoPE MLA (e.g. GLM-5.3-Flash).
    /// Linear layers hold recurrent conv+state; sparse MLA layers (`layer % period == period - 1`)
    /// hold one compressed latent tensor (`value = false`, `heads = 1`, `width = kv_lora_rank + qk_rope_head_dim`).
    LinearAndSparseMla {
        period: u64,
        kv_lora_rank: u64,
        q_lora_rank: u64,
        qk_nope_head_dim: u64,
        qk_rope_head_dim: u64,
        v_head_dim: u64,
        hc_mult: u64,
        index_n_heads: u64,
        index_head_dim: u64,
        index_topk: u64,
        index_kpool: u64,
        recurrent: RecurrentSpec,
    },
    /// Looped Multi-head Latent Attention + DSA (e.g. GLM-5.4):
    /// `prelude_layers + loop_layers * loop_cycles + coda_layers` logical layers,
    /// each caching one compressed joint MLA latent (`value = false`, `heads = 1`,
    /// `width = kv_lora_rank + qk_rope_head_dim`).
    LoopedMultiHeadLatent {
        prelude_layers: u64,
        loop_layers: u64,
        loop_cycles: u64,
        coda_layers: u64,
        loop_swa_window: u64,
        kv_lora_rank: u64,
        q_lora_rank: u64,
        qk_nope_head_dim: u64,
        qk_rope_head_dim: u64,
        v_head_dim: u64,
        index_n_heads: u64,
        index_head_dim: u64,
        index_topk: u64,
    },
}

/// Rotary position embedding contract.
#[derive(Clone, Copy, Debug)]
pub enum RopeSpec {
    Single {
        rope_type: &'static str,
        theta: f64,
        partial_rotary_factor: f64,
    },
    SplitSlidingFull {
        sliding_type: &'static str,
        sliding_theta: f64,
        full_type: &'static str,
        full_theta: f64,
        full_partial_rotary_factor: f64,
    },
    /// Per-layer `layer_rope_theta` with NoPE (`0`) on every `period`-th layer
    /// (e.g. Muse Glimmer 1.5).
    PerLayerNoPe {
        rope_type: &'static str,
        theta: f64,
        period: u64,
    },
    /// NoPE global attention (`nope == "nope"`) with base `rope_theta` (e.g. NemoChonk).
    NoPe {
        rope_theta: f64,
    },
    /// Relative position bias + log-attention scaling (e.g. Inkling 2 Mini).
    RelativeLogScaling {
        d_rel: u64,
        rel_extent: u64,
        log_scaling_n_floor: u64,
        log_scaling_alpha: f64,
    },
    /// YaRN rotary scaling (e.g. DeepSeek-V3 / V3.2 / V4).
    Yarn {
        theta: f64,
        factor: f64,
        original_max_position_embeddings: u64,
    },
    /// Partial rotary embeddings with top-level `rope_theta`, `rotary_dim`, and
    /// `partial_rotary_factor` (e.g. MiniMax-M3.1-Flash, MiniMax-M4).
    PartialRotary {
        theta: f64,
        rotary_dim: u64,
        partial_rotary_factor: f64,
    },
    /// NoPE MLA (`mla_use_nope == true`, `qk_rope_head_dim == 0`, e.g. GLM-5.3-Flash).
    MlaNoPe,
}

/// Mixture-of-Experts validation constraints.
#[derive(Clone, Copy, Debug)]
pub enum MoeSpec {
    /// Config must explicitly set `enable_moe_block == false`.
    DenseRequired,
    /// Config must set `enable_moe_block == true` and `num_experts == n`.
    GatedMoe { num_experts: u64 },
    /// Config must set `num_experts == n` (no `enable_moe_block` flag required).
    ExpertsOnly { num_experts: u64 },
    /// Config must set `moe.num_experts == n` (Mistral `params.json`) or top-level `num_experts == n`.
    NestedMoe { num_experts: u64 },
    /// Config must set `n_routed_experts`, `num_experts_per_tok`, and `n_shared_experts` (e.g. Inkling 2 Mini, DeepSeek, GLM-5).
    RoutedMoe {
        num_experts: u64,
        num_experts_per_tok: u64,
        num_shared_experts: u64,
    },
    /// Config must set `num_local_experts` (or `n_routed_experts`), `num_experts_per_tok`,
    /// and `n_shared_experts` (e.g. MiniMax-M3.1-Flash, MiniMax-M4).
    LocalRoutedMoe {
        num_experts: u64,
        num_experts_per_tok: u64,
        num_shared_experts: u64,
    },
    /// No MoE config constraints (dense model without `enable_moe_block`).
    None,
}

/// Shared-KV + per-layer-embedding constraints (e.g. Gemma4 E2B/E4B).
#[derive(Clone, Copy, Debug)]
pub enum SharedKvSpec {
    /// Config must have `num_kv_shared_layers == 0` (or absent).
    Unsupported,
    /// Config must match shared-KV and per-layer-embedding dimensions.
    Shared {
        num_kv_shared_layers: u64,
        hidden_size_per_layer_input: u64,
        vocab_size_per_layer_input: u64,
        sliding_window: u64,
        use_double_wide_mlp: bool,
        attention_k_eq_v: bool,
    },
    /// No `num_kv_shared_layers` check.
    NotApplicable,
}

/// Native prefix capture & rendering protocol.
#[derive(Clone, Copy, Debug)]
pub enum PrefixProtocol {
    /// Stock chat template + attention-only capture (`memory_profile` op).
    StockAttention,
    /// Adapter-rendered closed system prefix (`render_prefix` / `validate_prefix_text` ops).
    ClosedSystemPrefix {
        start: &'static str,
        end: &'static str,
    },
}

/// Declarative specification composing a dedicated model adapter.
#[derive(Clone, Copy, Debug)]
pub struct ModelSpec {
    pub id: &'static str,
    pub model_types: &'static [&'static str],
    pub num_hidden_layers: u64,
    pub hidden_size: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub max_memory_positions: u64,
    pub schedule: LayerSchedule,
    pub rope: RopeSpec,
    pub moe: MoeSpec,
    pub shared_kv: SharedKvSpec,
    pub prefix: PrefixProtocol,
}

impl ModelSpec {
    /// For shared-KV models, maps each layer index to its upstream K/V source layer.
    pub fn kv_source_layers(&self) -> Option<Vec<usize>> {
        let SharedKvSpec::Shared { num_kv_shared_layers, .. } = self.shared_kv else {
            return None;
        };
        let period = match self.schedule {
            LayerSchedule::SlidingAndFull { period, .. }
            | LayerSchedule::SlidingAndFullUniform { period, .. }
            | LayerSchedule::LinearAndFull { period, .. } => period as usize,
            LayerSchedule::HybridPattern { .. }
            | LayerSchedule::LoopedSlidingAndFull { .. }
            | LayerSchedule::MultiHeadLatent { .. }
            | LayerSchedule::SparseBlockGqa { .. }
            | LayerSchedule::LinearAndSparseMla { .. }
            | LayerSchedule::LoopedMultiHeadLatent { .. } => {
                return None;
            }
        };
        let layers = self.num_hidden_layers as usize;
        let unshared = layers.checked_sub(num_kv_shared_layers as usize)?;
        Some(
            (0..layers)
                .map(|layer| {
                    if layer < unshared {
                        layer
                    } else if layer % period == period - 1 {
                        unshared - 1
                    } else {
                        unshared - 2
                    }
                })
                .collect(),
        )
    }

    pub fn validate(&self, config: &Value) -> Result<()> {
        let c = config.get("text_config").unwrap_or(config);
        let allow_mistral_params = matches!(self.schedule, LayerSchedule::HybridPattern { .. });
        if let Some(model_type) = c["model_type"]
            .as_str()
            .or_else(|| config["model_type"].as_str())
        {
            ensure!(
                self.model_types.contains(&model_type),
                "wrong model for {}",
                self.id
            );
        } else {
            ensure!(
                allow_mistral_params && c["hybrid_layer_pattern"].is_string(),
                "wrong model for {}",
                self.id
            );
        }
        let is_mla = matches!(
            self.schedule,
            LayerSchedule::MultiHeadLatent { .. }
                | LayerSchedule::LinearAndSparseMla { .. }
                | LayerSchedule::LoopedMultiHeadLatent { .. }
        );
        for (hf_key, mistral_key, expected) in [
            ("num_hidden_layers", "n_layers", self.num_hidden_layers),
            ("hidden_size", "dim", self.hidden_size),
            ("num_attention_heads", "n_heads", self.num_attention_heads),
            ("num_key_value_heads", "n_kv_heads", self.num_key_value_heads),
        ] {
            let actual = c[hf_key]
                .as_u64()
                .or_else(|| allow_mistral_params.then(|| c[mistral_key].as_u64()).flatten());
            ensure!(actual == Some(expected), "{}: {hf_key} mismatch", self.id);
        }
        if !is_mla {
            let actual = c["head_dim"]
                .as_u64()
                .or_else(|| allow_mistral_params.then(|| c["head_dim"].as_u64()).flatten());
            ensure!(actual == Some(self.head_dim), "{}: head_dim mismatch", self.id);
        }

        match self.moe {
            MoeSpec::DenseRequired => {
                ensure!(c["enable_moe_block"] == false, "{}: expert architecture mismatch", self.id);
            }
            MoeSpec::GatedMoe { num_experts } => {
                ensure!(c["enable_moe_block"] == true, "{}: expert architecture mismatch", self.id);
                ensure!(c["num_experts"].as_u64() == Some(num_experts), "{}: expert count mismatch", self.id);
            }
            MoeSpec::ExpertsOnly { num_experts } => {
                ensure!(c["num_experts"].as_u64() == Some(num_experts), "{}: num_experts mismatch", self.id);
            }
            MoeSpec::NestedMoe { num_experts } => {
                let actual = c["moe"]["num_experts"]
                    .as_u64()
                    .or_else(|| c["num_experts"].as_u64());
                ensure!(actual == Some(num_experts), "{}: num_experts mismatch", self.id);
            }
            MoeSpec::RoutedMoe {
                num_experts,
                num_experts_per_tok,
                num_shared_experts,
            } => {
                ensure!(
                    c["n_routed_experts"].as_u64() == Some(num_experts),
                    "{}: n_routed_experts mismatch",
                    self.id
                );
                ensure!(
                    c["num_experts_per_tok"].as_u64() == Some(num_experts_per_tok),
                    "{}: num_experts_per_tok mismatch",
                    self.id
                );
                ensure!(
                    c["n_shared_experts"].as_u64() == Some(num_shared_experts),
                    "{}: n_shared_experts mismatch",
                    self.id
                );
            }
            MoeSpec::LocalRoutedMoe {
                num_experts,
                num_experts_per_tok,
                num_shared_experts,
            } => {
                let actual_experts = c["num_local_experts"]
                    .as_u64()
                    .or_else(|| c["n_routed_experts"].as_u64());
                ensure!(
                    actual_experts == Some(num_experts),
                    "{}: num_local_experts mismatch",
                    self.id
                );
                ensure!(
                    c["num_experts_per_tok"].as_u64() == Some(num_experts_per_tok),
                    "{}: num_experts_per_tok mismatch",
                    self.id
                );
                ensure!(
                    c["n_shared_experts"].as_u64() == Some(num_shared_experts),
                    "{}: n_shared_experts mismatch",
                    self.id
                );
            }
            MoeSpec::None => {}
        }

        match self.shared_kv {
            SharedKvSpec::Unsupported => {
                ensure!(
                    c["num_kv_shared_layers"].as_u64().unwrap_or(0) == 0,
                    "shared KV layers unsupported for {}",
                    self.id
                );
            }
            SharedKvSpec::Shared {
                num_kv_shared_layers,
                hidden_size_per_layer_input,
                vocab_size_per_layer_input,
                sliding_window,
                use_double_wide_mlp,
                attention_k_eq_v,
            } => {
                ensure!(
                    c["num_kv_shared_layers"].as_u64() == Some(num_kv_shared_layers),
                    "{}: shared KV layout mismatch",
                    self.id
                );
                ensure!(
                    c["hidden_size_per_layer_input"].as_u64() == Some(hidden_size_per_layer_input)
                        && c["vocab_size_per_layer_input"].as_u64() == Some(vocab_size_per_layer_input)
                        && c["sliding_window"].as_u64() == Some(sliding_window)
                        && c["use_double_wide_mlp"] == use_double_wide_mlp
                        && c["attention_k_eq_v"] == attention_k_eq_v,
                    "{}: per-layer embedding/attention mismatch",
                    self.id
                );
            }
            SharedKvSpec::NotApplicable => {}
        }

        match self.schedule {
            LayerSchedule::SlidingAndFull {
                period,
                global_head_dim,
                global_kv_heads,
            } => {
                let types = c["layer_types"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing layer layout"))?;
                ensure!(types.len() as u64 == self.num_hidden_layers, "{}: layer count mismatch", self.id);
                ensure!(
                    c["global_head_dim"].as_u64() == Some(global_head_dim),
                    "{}: global_head_dim mismatch",
                    self.id
                );
                match global_kv_heads {
                    Some(expected) => ensure!(
                        c["num_global_key_value_heads"].as_u64() == Some(expected),
                        "{}: num_global_key_value_heads mismatch",
                        self.id
                    ),
                    None => ensure!(
                        c["num_global_key_value_heads"].is_null(),
                        "{}: global KV override mismatch",
                        self.id
                    ),
                }
                for (i, kind) in types.iter().enumerate() {
                    let expected = if (i as u64) % period == period - 1 {
                        "full_attention"
                    } else {
                        "sliding_attention"
                    };
                    ensure!(kind == expected, "{}: layer {i} mismatch", self.id);
                }
            }
            LayerSchedule::SlidingAndFullUniform {
                period,
                sliding_window,
            } => {
                let types = c["layer_types"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing layer layout"))?;
                ensure!(types.len() as u64 == self.num_hidden_layers, "{}: layer count mismatch", self.id);
                ensure!(
                    c["sliding_window"].as_u64() == Some(sliding_window),
                    "{}: sliding_window mismatch",
                    self.id
                );
                for (i, kind) in types.iter().enumerate() {
                    let expected = if (i as u64) % period == period - 1 {
                        "full_attention"
                    } else {
                        "sliding_attention"
                    };
                    ensure!(kind == expected, "{}: layer {i} mismatch", self.id);
                }
            }
            LayerSchedule::LinearAndFull { period, recurrent } => {
                let types = c["layer_types"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing layer layout"))?;
                ensure!(types.len() as u64 == self.num_hidden_layers, "{}: layer count mismatch", self.id);
                for (key, expected) in [
                    ("linear_num_key_heads", recurrent.linear_num_key_heads),
                    ("linear_num_value_heads", recurrent.linear_num_value_heads),
                    ("linear_key_head_dim", recurrent.linear_key_head_dim),
                    ("linear_value_head_dim", recurrent.linear_value_head_dim),
                    ("linear_conv_kernel_dim", recurrent.linear_conv_kernel_dim),
                ] {
                    ensure!(c[key].as_u64() == Some(expected), "{}: {key} mismatch", self.id);
                }
                for (i, kind) in types.iter().enumerate() {
                    let expected = if (i as u64) % period == period - 1 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    };
                    ensure!(kind == expected, "{}: layer {i} mismatch", self.id);
                }
            }
            LayerSchedule::HybridPattern { pattern, recurrent } => {
                ensure!(
                    c["hybrid_layer_pattern"].as_str() == Some(pattern),
                    "{}: hybrid_layer_pattern mismatch",
                    self.id
                );
                ensure!(
                    pattern.len() as u64 == self.num_hidden_layers,
                    "{}: pattern length mismatch",
                    self.id
                );
                let gdp = &c["gdp"];
                for (hf_key, gdp_key, expected) in [
                    ("linear_num_key_heads", "n_qk_heads", recurrent.linear_num_key_heads),
                    ("linear_num_value_heads", "n_v_heads", recurrent.linear_num_value_heads),
                    ("linear_key_head_dim", "qk_head_dim", recurrent.linear_key_head_dim),
                    ("linear_value_head_dim", "v_head_dim", recurrent.linear_value_head_dim),
                    ("linear_conv_kernel_dim", "conv_kernel_size", recurrent.linear_conv_kernel_dim),
                ] {
                    let actual = gdp[gdp_key].as_u64().or_else(|| c[hf_key].as_u64());
                    ensure!(actual == Some(expected), "{}: {gdp_key} mismatch", self.id);
                }
            }
            LayerSchedule::LoopedSlidingAndFull {
                period,
                sliding_window,
                core_start,
                core_end,
                num_passes,
                gate_rank,
                sconv_kernel_size,
            } => {
                ensure!(
                    c["sliding_window_size"].as_u64() == Some(sliding_window),
                    "{}: sliding_window_size mismatch",
                    self.id
                );
                ensure!(
                    c["swa_head_dim"].as_u64() == Some(self.head_dim)
                        && c["swa_num_attention_heads"].as_u64() == Some(self.num_attention_heads)
                        && c["swa_num_key_value_heads"].as_u64() == Some(self.num_key_value_heads)
                        && c["sconv_kernel_size"].as_u64() == Some(sconv_kernel_size),
                    "{}: swa/sconv geometry mismatch",
                    self.id
                );
                let local_ids = c["local_layer_ids"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("{}: missing local_layer_ids", self.id))?;
                let expected_local: Vec<u64> = (0..self.num_hidden_layers)
                    .filter(|i| i % period != period - 1)
                    .collect();
                let actual_local: Option<Vec<u64>> =
                    local_ids.iter().map(|v| v.as_u64()).collect();
                ensure!(
                    actual_local.as_deref() == Some(expected_local.as_slice()),
                    "{}: local_layer_ids mismatch",
                    self.id
                );
                let lc = &c["loop_config"];
                ensure!(
                    lc["core_start"].as_u64() == Some(core_start)
                        && lc["core_end"].as_u64() == Some(core_end)
                        && lc["num_passes"].as_u64() == Some(num_passes)
                        && lc["gate_rank"].as_u64() == Some(gate_rank)
                        && lc["is_varloop"] == false,
                    "{}: loop_config mismatch",
                    self.id
                );
            }
            LayerSchedule::MultiHeadLatent {
                kv_lora_rank,
                q_lora_rank,
                qk_rope_head_dim,
                qk_nope_head_dim,
                v_head_dim,
                o_lora_rank,
                hc_mult,
                index_n_heads,
                index_head_dim,
                index_topk,
            } => {
                let actual_kv_rank = c["kv_lora_rank"]
                    .as_u64()
                    .or_else(|| c["head_dim"].as_u64());
                ensure!(
                    actual_kv_rank == Some(kv_lora_rank),
                    "{}: kv_lora_rank mismatch",
                    self.id
                );
                ensure!(
                    c["q_lora_rank"].as_u64() == Some(q_lora_rank)
                        && c["qk_rope_head_dim"].as_u64() == Some(qk_rope_head_dim),
                    "{}: MLA projection geometry mismatch",
                    self.id
                );
                if let Some(expected) = qk_nope_head_dim {
                    ensure!(
                        c["qk_nope_head_dim"].as_u64() == Some(expected),
                        "{}: qk_nope_head_dim mismatch",
                        self.id
                    );
                }
                if let Some(expected) = v_head_dim {
                    ensure!(
                        c["v_head_dim"].as_u64() == Some(expected),
                        "{}: v_head_dim mismatch",
                        self.id
                    );
                }
                if let Some(expected) = o_lora_rank {
                    ensure!(
                        c["o_lora_rank"].as_u64() == Some(expected),
                        "{}: o_lora_rank mismatch",
                        self.id
                    );
                }
                if let Some(expected) = hc_mult {
                    ensure!(
                        c["hc_mult"].as_u64() == Some(expected),
                        "{}: hc_mult mismatch",
                        self.id
                    );
                }
                match (index_n_heads, index_head_dim, index_topk) {
                    (Some(nh), Some(hd), Some(tk)) => {
                        ensure!(
                            c["index_n_heads"].as_u64() == Some(nh)
                                && c["index_head_dim"].as_u64() == Some(hd)
                                && c["index_topk"].as_u64() == Some(tk),
                            "{}: DSA sparse indexer geometry mismatch",
                            self.id
                        );
                    }
                    (None, None, None) => {
                        ensure!(
                            c["index_topk"].is_null(),
                            "{}: unexpected DSA sparse indexer",
                            self.id
                        );
                    }
                    _ => anyhow::bail!("{}: incomplete DSA indexer spec", self.id),
                }
            }
            LayerSchedule::SparseBlockGqa {
                sparse_block_size,
                sparse_topk_blocks,
                sparse_index_dim,
                sparse_num_index_heads,
            } => {
                let sac = &c["sparse_attention_config"];
                ensure!(
                    sac["use_sparse_attention"] == true
                        && sac["sparse_block_size"].as_u64() == Some(sparse_block_size)
                        && sac["sparse_topk_blocks"].as_u64() == Some(sparse_topk_blocks),
                    "{}: sparse_attention_config mismatch",
                    self.id
                );
                if let Some(expected) = sparse_index_dim {
                    ensure!(
                        sac["sparse_index_dim"].as_u64() == Some(expected),
                        "{}: sparse_index_dim mismatch",
                        self.id
                    );
                }
                if let Some(expected) = sparse_num_index_heads {
                    ensure!(
                        sac["sparse_num_index_heads"].as_u64() == Some(expected),
                        "{}: sparse_num_index_heads mismatch",
                        self.id
                    );
                }
            }
            LayerSchedule::LinearAndSparseMla {
                period,
                kv_lora_rank,
                q_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim,
                v_head_dim,
                hc_mult,
                index_n_heads,
                index_head_dim,
                index_topk,
                index_kpool,
                recurrent,
            } => {
                let types = c["layer_types"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("{}: missing layer_types", self.id))?;
                ensure!(
                    types.len() as u64 == self.num_hidden_layers,
                    "{}: layer_types length mismatch",
                    self.id
                );
                for (i, kind) in types.iter().enumerate() {
                    let expected = if (i as u64) % period == period - 1 {
                        "deepseek_sparse_attention"
                    } else {
                        "linear_attention"
                    };
                    ensure!(kind == expected, "{}: layer {i} mismatch", self.id);
                }
                let lac = &c["linear_attn_config"];
                ensure!(
                    lac["num_heads"].as_u64() == Some(recurrent.linear_num_key_heads)
                        && lac["head_dim"].as_u64() == Some(recurrent.linear_key_head_dim)
                        && lac["short_conv_kernel_size"].as_u64()
                            == Some(recurrent.linear_conv_kernel_dim),
                    "{}: linear_attn_config mismatch",
                    self.id
                );
                ensure!(
                    c["kv_lora_rank"].as_u64() == Some(kv_lora_rank)
                        && c["q_lora_rank"].as_u64() == Some(q_lora_rank)
                        && c["qk_nope_head_dim"].as_u64() == Some(qk_nope_head_dim)
                        && c["qk_rope_head_dim"].as_u64() == Some(qk_rope_head_dim)
                        && c["v_head_dim"].as_u64() == Some(v_head_dim)
                        && c["hc_mult"].as_u64() == Some(hc_mult)
                        && c["index_n_heads"].as_u64() == Some(index_n_heads)
                        && c["index_head_dim"].as_u64() == Some(index_head_dim)
                        && c["index_topk"].as_u64() == Some(index_topk)
                        && c["index_kpool"].as_u64() == Some(index_kpool),
                    "{}: hybrid MLA/DSA geometry mismatch",
                    self.id
                );
            }
            LayerSchedule::LoopedMultiHeadLatent {
                prelude_layers,
                loop_layers,
                loop_cycles,
                coda_layers,
                loop_swa_window,
                kv_lora_rank,
                q_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim,
                v_head_dim,
                index_n_heads,
                index_head_dim,
                index_topk,
            } => {
                ensure!(
                    c["loop_prelude_layers"].as_u64() == Some(prelude_layers)
                        && c["loop_layers"].as_u64() == Some(loop_layers)
                        && c["loop_cycles"].as_u64() == Some(loop_cycles)
                        && c["loop_coda_layers"].as_u64() == Some(coda_layers)
                        && c["loop_swa_window"].as_u64() == Some(loop_swa_window),
                    "{}: loop transformer layout mismatch",
                    self.id
                );
                ensure!(
                    c["kv_lora_rank"].as_u64() == Some(kv_lora_rank)
                        && c["q_lora_rank"].as_u64() == Some(q_lora_rank)
                        && c["qk_nope_head_dim"].as_u64() == Some(qk_nope_head_dim)
                        && c["qk_rope_head_dim"].as_u64() == Some(qk_rope_head_dim)
                        && c["v_head_dim"].as_u64() == Some(v_head_dim)
                        && c["index_n_heads"].as_u64() == Some(index_n_heads)
                        && c["index_head_dim"].as_u64() == Some(index_head_dim)
                        && c["index_topk"].as_u64() == Some(index_topk),
                    "{}: looped MLA/DSA geometry mismatch",
                    self.id
                );
            }
        }

        match self.rope {
            RopeSpec::Single {
                rope_type,
                theta,
                partial_rotary_factor,
            } => {
                ensure!(
                    c["rope_parameters"]["rope_type"] == rope_type
                        && c["rope_parameters"]["rope_theta"].as_f64() == Some(theta)
                        && c["rope_parameters"]["partial_rotary_factor"].as_f64()
                            == Some(partial_rotary_factor),
                    "{}: position implementation mismatch",
                    self.id
                );
            }
            RopeSpec::SplitSlidingFull {
                sliding_type,
                sliding_theta,
                full_type,
                full_theta,
                full_partial_rotary_factor,
            } => {
                ensure!(
                    c["rope_parameters"]["sliding_attention"]["rope_type"] == sliding_type
                        && c["rope_parameters"]["sliding_attention"]["rope_theta"].as_f64()
                            == Some(sliding_theta)
                        && c["rope_parameters"]["full_attention"]["rope_type"] == full_type
                        && c["rope_parameters"]["full_attention"]["rope_theta"].as_f64()
                            == Some(full_theta)
                        && c["rope_parameters"]["full_attention"]["partial_rotary_factor"]
                            .as_f64()
                            == Some(full_partial_rotary_factor),
                    "{}: position implementation mismatch",
                    self.id
                );
            }
            RopeSpec::PerLayerNoPe {
                rope_type,
                theta,
                period,
            } => {
                ensure!(
                    c["rope_parameters"]["rope_type"] == rope_type
                        && c["rope_parameters"]["rope_theta"].as_f64() == Some(theta),
                    "{}: position implementation mismatch",
                    self.id
                );
                let thetas = c["layer_rope_theta"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("{}: missing layer_rope_theta", self.id))?;
                ensure!(
                    thetas.len() as u64 == self.num_hidden_layers,
                    "{}: layer_rope_theta length mismatch",
                    self.id
                );
                for (i, v) in thetas.iter().enumerate() {
                    let expected = if (i as u64) % period == period - 1 {
                        0.0
                    } else {
                        theta
                    };
                    ensure!(
                        v.as_f64() == Some(expected),
                        "{}: layer_rope_theta[{i}] mismatch",
                        self.id
                    );
                }
            }
            RopeSpec::NoPe { rope_theta } => {
                let actual_theta = c["rope_theta"]
                    .as_f64()
                    .or_else(|| c["rope_parameters"]["rope_theta"].as_f64());
                ensure!(
                    c["nope"] == "nope" && actual_theta == Some(rope_theta),
                    "{}: position implementation mismatch",
                    self.id
                );
            }
            RopeSpec::RelativeLogScaling {
                d_rel,
                rel_extent,
                log_scaling_n_floor,
                log_scaling_alpha,
            } => {
                ensure!(
                    c["d_rel"].as_u64() == Some(d_rel)
                        && c["rel_extent"].as_u64() == Some(rel_extent)
                        && c["log_scaling_n_floor"].as_u64() == Some(log_scaling_n_floor)
                        && c["log_scaling_alpha"].as_f64() == Some(log_scaling_alpha),
                    "{}: position implementation mismatch",
                    self.id
                );
            }
            RopeSpec::Yarn {
                theta,
                factor,
                original_max_position_embeddings,
            } => {
                let actual_theta = c["rope_theta"]
                    .as_f64()
                    .or_else(|| c["rope_parameters"]["rope_theta"].as_f64());
                let scaling = if c["rope_scaling"].is_object() {
                    &c["rope_scaling"]
                } else {
                    &c["rope_parameters"]
                };
                let rope_type = scaling["type"]
                    .as_str()
                    .or_else(|| scaling["rope_type"].as_str());
                ensure!(
                    actual_theta == Some(theta)
                        && rope_type == Some("yarn")
                        && scaling["factor"].as_f64() == Some(factor)
                        && scaling["original_max_position_embeddings"].as_u64()
                            == Some(original_max_position_embeddings),
                    "{}: YaRN position implementation mismatch",
                    self.id
                );
            }
            RopeSpec::PartialRotary {
                theta,
                rotary_dim,
                partial_rotary_factor,
            } => {
                let actual_theta = c["rope_theta"]
                    .as_f64()
                    .or_else(|| c["rope_parameters"]["rope_theta"].as_f64());
                let actual_factor = c["partial_rotary_factor"]
                    .as_f64()
                    .or_else(|| c["rope_parameters"]["partial_rotary_factor"].as_f64());
                ensure!(
                    actual_theta == Some(theta)
                        && c["rotary_dim"].as_u64() == Some(rotary_dim)
                        && actual_factor == Some(partial_rotary_factor),
                    "{}: partial rotary position implementation mismatch",
                    self.id
                );
            }
            RopeSpec::MlaNoPe => {
                ensure!(
                    c["mla_use_nope"] == true && c["qk_rope_head_dim"].as_u64() == Some(0),
                    "{}: MLA NoPE position implementation mismatch",
                    self.id
                );
            }
        }
        Ok(())
    }

    fn logical_layers(&self) -> u64 {
        match self.schedule {
            LayerSchedule::LoopedSlidingAndFull {
                core_start,
                core_end,
                num_passes,
                ..
            } => core_start + (core_end - core_start) * num_passes + (self.num_hidden_layers - core_end),
            LayerSchedule::LoopedMultiHeadLatent {
                prelude_layers,
                loop_layers,
                loop_cycles,
                coda_layers,
                ..
            } => prelude_layers + loop_layers * loop_cycles + coda_layers,
            _ => self.num_hidden_layers,
        }
    }

    fn is_recurrent(&self) -> bool {
        matches!(
            self.schedule,
            LayerSchedule::LinearAndFull { .. }
                | LayerSchedule::HybridPattern { .. }
                | LayerSchedule::LinearAndSparseMla { .. }
        )
    }

    fn describe(&self) -> Value {
        let recurrent = self.is_recurrent();
        let (capture_rpc, capture_argument, prefix_renderer) = match self.prefix {
            PrefixProtocol::StockAttention => ("aimee_attention_capture_begin", "text", "stock"),
            PrefixProtocol::ClosedSystemPrefix { .. } => {
                ("aimee_capture_begin", "context", "adapter")
            }
        };
        let mut desc = json!({
            "adapter": self.id,
            "positioning": "native-prefix-absolute-v1",
            "recurrent": recurrent,
            "layers": self.logical_layers(),
            "capture_rpc": capture_rpc,
            "capture_argument": capture_argument,
            "prefix_renderer": prefix_renderer,
        });
        if let LayerSchedule::LoopedSlidingAndFull { num_passes, .. } = self.schedule {
            desc["physical_layers"] = json!(self.num_hidden_layers);
            desc["loop_passes"] = json!(num_passes);
        }
        if let LayerSchedule::MultiHeadLatent {
            kv_lora_rank,
            qk_rope_head_dim,
            index_topk,
            ..
        } = self.schedule
        {
            desc["attention"] = json!("mla");
            desc["kv_latent_width"] = json!(kv_lora_rank + qk_rope_head_dim);
            desc["sparse_indexer"] = json!(index_topk.is_some());
        }
        if let LayerSchedule::SparseBlockGqa {
            sparse_block_size,
            sparse_topk_blocks,
            ..
        } = self.schedule
        {
            desc["attention"] = json!("sparse_block_gqa");
            desc["sparse_block_size"] = json!(sparse_block_size);
            desc["sparse_topk_blocks"] = json!(sparse_topk_blocks);
        }
        if let LayerSchedule::LinearAndSparseMla {
            kv_lora_rank,
            qk_rope_head_dim,
            ..
        } = self.schedule
        {
            desc["attention"] = json!("mla");
            desc["kv_latent_width"] = json!(kv_lora_rank + qk_rope_head_dim);
            desc["sparse_indexer"] = json!(true);
        }
        if let LayerSchedule::LoopedMultiHeadLatent {
            loop_cycles,
            kv_lora_rank,
            qk_rope_head_dim,
            ..
        } = self.schedule
        {
            desc["physical_layers"] = json!(self.num_hidden_layers);
            desc["loop_cycles"] = json!(loop_cycles);
            desc["attention"] = json!("mla");
            desc["kv_latent_width"] = json!(kv_lora_rank + qk_rope_head_dim);
            desc["sparse_indexer"] = json!(true);
        }
        if let Some(sources) = self.kv_source_layers() {
            desc["kv_source_layers"] = json!(sources);
        }
        desc
    }

    fn handle_positions(&self, input: &Value) -> Result<Value> {
        let mut rows: Vec<Vec<i64>> = serde_json::from_value(input["positions"].clone())?;
        let ranges: Vec<(usize, usize, i64)> = serde_json::from_value(input["ranges"].clone())?;
        ensure!(!rows.is_empty() && rows.len() <= 3, "invalid position rows");
        let n = rows[0].len();
        ensure!(
            rows.iter().all(|r| r.len() == n && r.iter().all(|&p| p >= 0)),
            "invalid live positions"
        );
        let max_mem = self.max_memory_positions as i64;
        let mut end = 0;
        for (start, stop, memory) in ranges {
            ensure!(
                start == end && stop >= start && stop <= n && (0..=max_mem).contains(&memory),
                "invalid memory position mapping"
            );
            for row in &mut rows {
                for position in &mut row[start..stop] {
                    *position = position
                        .checked_add(memory)
                        .ok_or_else(|| anyhow::anyhow!("position overflow"))?;
                }
            }
            end = stop;
        }
        ensure!(end == n, "incomplete position mapping");
        Ok(json!(rows))
    }

    fn handle_segments(&self, input: &Value) -> Result<Value> {
        let segments = input["segments"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing segments"))?;
        let expected_segments = match self.schedule {
            LayerSchedule::SlidingAndFull { .. }
            | LayerSchedule::SlidingAndFullUniform { .. }
            | LayerSchedule::SparseBlockGqa { .. } => (self.num_hidden_layers as usize) * 2,
            LayerSchedule::LoopedSlidingAndFull { .. } => (self.logical_layers() as usize) * 2,
            LayerSchedule::LinearAndFull { period, .. } => {
                ((self.num_hidden_layers / period) as usize) * 2
            }
            LayerSchedule::HybridPattern { pattern, .. } => {
                pattern.bytes().filter(|&b| b == b'*').count() * 2
            }
            LayerSchedule::MultiHeadLatent { .. } => self.num_hidden_layers as usize,
            LayerSchedule::LinearAndSparseMla { period, .. } => {
                (self.num_hidden_layers / period) as usize
            }
            LayerSchedule::LoopedMultiHeadLatent { .. } => self.logical_layers() as usize,
        };
        let max_layer = self.logical_layers();
        ensure!(segments.len() == expected_segments, "incomplete {} memory", self.id);
        let mut seen = BTreeSet::new();
        let count = input["positions"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("missing memory length"))?;
        ensure!(
            (1..=self.max_memory_positions).contains(&count),
            "invalid memory length"
        );
        for s in segments {
            let layer = s["layer"]
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("invalid layer"))?;
            let value = s["value"]
                .as_bool()
                .ok_or_else(|| anyhow::anyhow!("invalid segment"))?;
            ensure!(
                layer < max_layer && seen.insert((layer, value)),
                "duplicate or invalid layer"
            );
            let (expected_heads, expected_width) = match self.schedule {
                LayerSchedule::SlidingAndFull {
                    period,
                    global_head_dim,
                    global_kv_heads,
                } => {
                    let global = layer % period == period - 1;
                    let heads = if global {
                        global_kv_heads.unwrap_or(self.num_key_value_heads)
                    } else {
                        self.num_key_value_heads
                    };
                    let width = if global { global_head_dim } else { self.head_dim };
                    (heads, width)
                }
                LayerSchedule::SlidingAndFullUniform { .. }
                | LayerSchedule::LoopedSlidingAndFull { .. }
                | LayerSchedule::SparseBlockGqa { .. } => {
                    (self.num_key_value_heads, self.head_dim)
                }
                LayerSchedule::LinearAndFull { period, .. } => {
                    ensure!(layer % period == period - 1, "invalid attention layer");
                    (self.num_key_value_heads, self.head_dim)
                }
                LayerSchedule::HybridPattern { pattern, .. } => {
                    ensure!(
                        pattern.as_bytes().get(layer as usize) == Some(&b'*'),
                        "invalid attention layer"
                    );
                    (self.num_key_value_heads, self.head_dim)
                }
                LayerSchedule::MultiHeadLatent {
                    kv_lora_rank,
                    qk_rope_head_dim,
                    ..
                }
                | LayerSchedule::LoopedMultiHeadLatent {
                    kv_lora_rank,
                    qk_rope_head_dim,
                    ..
                } => {
                    ensure!(!value, "MLA caches a single joint compressed latent per layer");
                    (1, kv_lora_rank + qk_rope_head_dim)
                }
                LayerSchedule::LinearAndSparseMla {
                    period,
                    kv_lora_rank,
                    qk_rope_head_dim,
                    ..
                } => {
                    ensure!(layer % period == period - 1, "invalid sparse MLA layer");
                    ensure!(!value, "MLA caches a single joint compressed latent per layer");
                    (1, kv_lora_rank + qk_rope_head_dim)
                }
            };
            ensure!(
                s["heads"].as_u64() == Some(expected_heads)
                    && s["width"].as_u64() == Some(expected_width)
                    && s["positions"].as_u64() == Some(count),
                "{} memory geometry mismatch",
                self.id
            );
        }
        if input["op"] == "publish" {
            return super::publication::publish(input, self.id);
        }
        Ok(json!({"adapter": self.id, "positioning": "native-prefix-absolute-v1"}))
    }

    fn handle_memory_profile(&self, input: &Value) -> Result<Value> {
        let profile = &input["profile"];
        let root = Path::new(
            input["model_root"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("missing model root"))?,
        );
        let config_path = if root.join("config.json").is_file() {
            root.join("config.json")
        } else {
            root.join("params.json")
        };
        let tokenizer_path = if root.join("tokenizer.json").is_file() {
            root.join("tokenizer.json")
        } else {
            root.join("tekken.json")
        };
        let config = std::fs::read(config_path)?;
        let tokenizer = std::fs::read(tokenizer_path)?;
        ensure!(
            profile["adapter"] == self.id && profile["positioning"] == "native-prefix-absolute-v1",
            "wrong dedicated publication for {}",
            self.id
        );
        ensure!(
            profile["model_config_sha256"] == format!("{:x}", Sha256::digest(&config))
                && profile["tokenizer_sha256"] == format!("{:x}", Sha256::digest(&tokenizer)),
            "{} checkpoint identity mismatch",
            self.id
        );
        let weights = input["weights_sha256"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing quantized checkpoint binding"))?;
        ensure!(
            weights.len() == 64
                && weights
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "invalid quantized checkpoint binding"
        );
        ensure!(
            profile["weights_sha256"] == weights
                && profile["weight_profile"] == input["weight_profile"]
                && profile["versions"] == input["versions"],
            "{} precision/runtime mismatch",
            self.id
        );
        Ok(json!({"adapter": self.id}))
    }

    fn handle_render_prefix(&self, input: &Value, start: &str, end: &str) -> Result<Value> {
        let context = input["context"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing system context"))?;
        let facts = input["facts"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing source facts"))?;
        ensure!((1..=32).contains(&facts.len()), "invalid source working set");
        let facts = facts
            .iter()
            .map(|fact| {
                fact.as_str()
                    .filter(|text| !text.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("invalid source fact"))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            context.len() + facts.iter().map(|fact| fact.len()).sum::<usize>() <= 1024 * 1024,
            "source working set exceeds limit"
        );
        Ok(json!({
            "text": format!("{start}{}\n\nAuthoritative memory:\n{}{end}", context.trim(), facts.join("\n"))
        }))
    }

    fn handle_validate_prefix_text(&self, input: &Value, start: &str, end: &str) -> Result<Value> {
        let context = input["context"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing system context"))?;
        let text = input["text"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing prefix text"))?;
        let expected = format!("{start}{}\n\nAuthoritative memory:\n", context.trim());
        ensure!(
            text.starts_with(&expected) && text.ends_with(end),
            "capture requires a closed authoritative system prefix"
        );
        Ok(json!({"adapter": self.id}))
    }

    fn handle_recurrent_layout(
        &self,
        input: &Value,
        linear_layers: usize,
        is_linear_layer: impl Fn(u64) -> bool,
        recurrent: &RecurrentSpec,
    ) -> Result<Value> {
        let layouts = input["layouts"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing recurrent layouts"))?;
        ensure!(layouts.len() == linear_layers * 2, "incomplete recurrent prefix");
        let mut seen = BTreeSet::new();
        let mut end = 0u64;
        for layout in layouts {
            let layer = layout["layer"]
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("invalid layer"))?;
            let part = layout["part"].as_str().unwrap_or("");
            ensure!(
                layer < self.num_hidden_layers
                    && is_linear_layer(layer)
                    && seen.insert((layer, part.to_string())),
                "invalid recurrent layer"
            );
            let (shape, bytes) = match part {
                "conv" => {
                    ensure!(layout["dtype"] == "bf16", "conv dtype mismatch");
                    (
                        json!([1, recurrent.conv_channels(), recurrent.linear_conv_kernel_dim]),
                        recurrent.conv_bytes(),
                    )
                }
                "recurrent" => {
                    ensure!(layout["dtype"] == "f32", "recurrent dtype mismatch");
                    (
                        json!([
                            1,
                            recurrent.linear_num_value_heads,
                            recurrent.linear_key_head_dim,
                            recurrent.linear_value_head_dim
                        ]),
                        recurrent.recurrent_bytes(),
                    )
                }
                _ => anyhow::bail!("invalid recurrent part"),
            };
            ensure!(
                layout["shape"] == shape
                    && layout["bytes"].as_u64() == Some(bytes)
                    && layout["offset"].as_u64() == Some(end),
                "recurrent extent mismatch"
            );
            end += bytes;
        }
        ensure!(input["bytes"].as_u64() == Some(end), "recurrent payload mismatch");
        Ok(json!({"bytes": end}))
    }

    fn handle_seed_needed(input: &Value) -> Result<Value> {
        let rows: Vec<(bool, u64, i64)> = serde_json::from_value(input["requests"].clone())?;
        Ok(json!(rows.iter().any(|(memory, computed, _)| *memory && *computed == 0)))
    }

    fn handle_seed_plan(input: &Value) -> Result<Value> {
        let rows: Vec<(bool, u64, i64)> = serde_json::from_value(input["requests"].clone())?;
        let capacity = input["capacity"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("missing cache capacity"))?;
        let mut targets = BTreeSet::new();
        let mut seed = Vec::new();
        for (i, (memory, computed, slot)) in rows.iter().enumerate() {
            ensure!(*slot >= 0 && (*slot as u64) < capacity, "cache slot out of bounds");
            if *memory && *computed == 0 {
                ensure!(targets.insert(*slot), "requests share a private cache slot");
                seed.push(i);
            }
        }
        Ok(json!(seed))
    }

    /// Execute any adapter ABI request against this composed model specification.
    pub fn request(&self, input: &Value) -> Result<Value> {
        self.validate(&input["config"])?;
        match input["op"].as_str() {
            Some("describe") => Ok(self.describe()),
            Some("positions") => self.handle_positions(input),
            Some("segments" | "publish") => self.handle_segments(input),
            Some("memory_profile") if !self.is_recurrent() => {
                self.handle_memory_profile(input)
            }
            Some("render_prefix") => match self.prefix {
                PrefixProtocol::ClosedSystemPrefix { start, end } => {
                    self.handle_render_prefix(input, start, end)
                }
                _ => anyhow::bail!("unsupported {} operation", self.id),
            },
            Some("validate_prefix_text") => match self.prefix {
                PrefixProtocol::ClosedSystemPrefix { start, end } => {
                    self.handle_validate_prefix_text(input, start, end)
                }
                _ => anyhow::bail!("unsupported {} operation", self.id),
            },
            Some("recurrent_layout") => match self.schedule {
                LayerSchedule::LinearAndFull { period, recurrent }
                | LayerSchedule::LinearAndSparseMla {
                    period, recurrent, ..
                } => {
                    let linear_layers =
                        (self.num_hidden_layers - self.num_hidden_layers / period) as usize;
                    self.handle_recurrent_layout(
                        input,
                        linear_layers,
                        |layer| layer % period != period - 1,
                        &recurrent,
                    )
                }
                LayerSchedule::HybridPattern { pattern, recurrent } => {
                    let linear_layers = pattern.bytes().filter(|&b| b == b'M').count();
                    self.handle_recurrent_layout(
                        input,
                        linear_layers,
                        |layer| pattern.as_bytes().get(layer as usize) == Some(&b'M'),
                        &recurrent,
                    )
                }
                _ => anyhow::bail!("unsupported {} operation", self.id),
            },
            Some("seed_needed") if self.is_recurrent() => Self::handle_seed_needed(input),
            Some("seed_plan") if self.is_recurrent() => Self::handle_seed_plan(input),
            _ => anyhow::bail!("unsupported {} operation", self.id),
        }
    }
}

/// Standard Gemma4 RoPE parameters shared across the Gemma4 family.
pub const GEMMA4_ROPE: RopeSpec = RopeSpec::SplitSlidingFull {
    sliding_type: "default",
    sliding_theta: 10000.0,
    full_type: "proportional",
    full_theta: 1000000.0,
    full_partial_rotary_factor: 0.25,
};

/// Standard Qwen hybrid RoPE parameters shared across Qwen 3.8 / Qwen4.
pub const QWEN_HYBRID_ROPE: RopeSpec = RopeSpec::Single {
    rope_type: "default",
    theta: 10000000.0,
    partial_rotary_factor: 0.25,
};

/// Standard Qwen closed system-prefix markers.
pub const QWEN_PREFIX: PrefixProtocol = PrefixProtocol::ClosedSystemPrefix {
    start: "<|im_start|>system\n",
    end: "<|im_end|>\n",
};

/// Standard DeepSeek closed system-prefix markers (`DeepSeek-V3` / `V3.2` / `V4`).
pub const DEEPSEEK_PREFIX: PrefixProtocol = PrefixProtocol::ClosedSystemPrefix {
    start: "<｜begin▁of▁sentence｜>",
    end: "\n\n",
};

/// Standard MiniMax M3.1 / M4 closed system-prefix markers (`]~!b[]~b]system\n...[e~[\n`).
pub const MINIMAX_PREFIX: PrefixProtocol = PrefixProtocol::ClosedSystemPrefix {
    start: "]~!b[]~b]system\n",
    end: "[e~[\n",
};

/// Standard GLM-5 closed system-prefix markers (`[gMASK]<sop><|system|>\n...\n`).
pub const GLM_PREFIX: PrefixProtocol = PrefixProtocol::ClosedSystemPrefix {
    start: "[gMASK]<sop><|system|>\n",
    end: "\n",
};

/// Base Gated DeltaNet recurrent spec inherited by Qwen hybrid models.
pub const QWEN_GDN_BASE: RecurrentSpec = RecurrentSpec {
    linear_num_key_heads: 16,
    linear_num_value_heads: 32,
    linear_key_head_dim: 128,
    linear_value_head_dim: 128,
    linear_conv_kernel_dim: 4,
};

impl LayerSchedule {
    pub const fn gemma4(period: u64, global_kv_heads: Option<u64>) -> Self {
        Self::SlidingAndFull {
            period,
            global_head_dim: 512,
            global_kv_heads,
        }
    }

    pub const fn qwen_hybrid(recurrent: RecurrentSpec) -> Self {
        Self::LinearAndFull {
            period: 4,
            recurrent,
        }
    }
}

impl SharedKvSpec {
    pub const fn gemma4_ple(num_kv_shared_layers: u64, use_double_wide_mlp: bool) -> Self {
        Self::Shared {
            num_kv_shared_layers,
            hidden_size_per_layer_input: 256,
            vocab_size_per_layer_input: 262144,
            sliding_window: 512,
            use_double_wide_mlp,
            attention_k_eq_v: false,
        }
    }
}

/// Composable Gemma4 family base inherited via `..GEMMA4_BASE`.
pub const GEMMA4_BASE: ModelSpec = ModelSpec {
    id: "",
    model_types: &["gemma4_text", "gemma4_unified_text"],
    num_hidden_layers: 0,
    hidden_size: 0,
    num_attention_heads: 0,
    num_key_value_heads: 0,
    head_dim: 256,
    max_memory_positions: 1024,
    schedule: LayerSchedule::gemma4(6, None),
    rope: GEMMA4_ROPE,
    moe: MoeSpec::DenseRequired,
    shared_kv: SharedKvSpec::Unsupported,
    prefix: PrefixProtocol::StockAttention,
};

/// Composable Qwen hybrid family base inherited via `..QWEN_HYBRID_BASE`.
pub const QWEN_HYBRID_BASE: ModelSpec = ModelSpec {
    id: "",
    model_types: &["qwen3_5_text"],
    num_hidden_layers: 0,
    hidden_size: 0,
    num_attention_heads: 0,
    num_key_value_heads: 0,
    head_dim: 256,
    max_memory_positions: 2048,
    schedule: LayerSchedule::qwen_hybrid(QWEN_GDN_BASE),
    rope: QWEN_HYBRID_ROPE,
    moe: MoeSpec::None,
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: QWEN_PREFIX,
};

/// Declare a dedicated model adapter's public functions and C ABI symbol from its [`ModelSpec`].
macro_rules! define_model_adapter {
    ($abi_fn:ident, $spec:ident) => {
        pub const ID: &str = $spec.id;
        pub fn validate(config: &serde_json::Value) -> anyhow::Result<()> {
            $spec.validate(config)
        }
        pub fn request(input: &serde_json::Value) -> anyhow::Result<serde_json::Value> {
            $spec.request(input)
        }
        /// # Safety
        /// Input is a live NUL-terminated JSON string; release result with `aimee_model_adapter_result_free`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $abi_fn(
            input: *const std::ffi::c_char,
        ) -> *mut std::ffi::c_char {
            unsafe { super::abi::call(input, request) }
        }
    };
}
pub(super) use define_model_adapter;
