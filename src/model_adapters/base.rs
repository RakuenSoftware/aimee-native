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

/// How non-full-attention layers behave in a periodic layer schedule.
#[derive(Clone, Copy, Debug)]
pub enum LayerSchedule {
    /// Periodic sliding + full attention (e.g. Gemma4).
    SlidingAndFull {
        period: u64,
        global_head_dim: u64,
        /// `Some(n)` requires `num_global_key_value_heads == n` in config;
        /// `None` requires `num_global_key_value_heads` to be null and uses `kv_heads`.
        global_kv_heads: Option<u64>,
    },
    /// Periodic linear recurrent + full attention (e.g. Qwen 3.8 / Qwen4).
    LinearAndFull {
        period: u64,
        recurrent: RecurrentSpec,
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
            | LayerSchedule::LinearAndFull { period, .. } => period as usize,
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
        ensure!(
            c["model_type"]
                .as_str()
                .is_some_and(|t| self.model_types.contains(&t)),
            "wrong model for {}",
            self.id
        );
        for (key, expected) in [
            ("num_hidden_layers", self.num_hidden_layers),
            ("hidden_size", self.hidden_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
        ] {
            ensure!(c[key].as_u64() == Some(expected), "{}: {key} mismatch", self.id);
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

        let types = c["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing layer layout"))?;
        ensure!(types.len() as u64 == self.num_hidden_layers, "{}: layer count mismatch", self.id);

        match self.schedule {
            LayerSchedule::SlidingAndFull {
                period,
                global_head_dim,
                global_kv_heads,
            } => {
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
            LayerSchedule::LinearAndFull { period, recurrent } => {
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
        }
        Ok(())
    }

    fn describe(&self) -> Value {
        let recurrent = matches!(self.schedule, LayerSchedule::LinearAndFull { .. });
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
            "layers": self.num_hidden_layers,
            "capture_rpc": capture_rpc,
            "capture_argument": capture_argument,
            "prefix_renderer": prefix_renderer,
        });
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
        let expected_layers = match self.schedule {
            LayerSchedule::SlidingAndFull { .. } => self.num_hidden_layers as usize,
            LayerSchedule::LinearAndFull { period, .. } => {
                (self.num_hidden_layers / period) as usize
            }
        };
        ensure!(segments.len() == expected_layers * 2, "incomplete {} memory", self.id);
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
                layer < self.num_hidden_layers && seen.insert((layer, value)),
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
                LayerSchedule::LinearAndFull { period, .. } => {
                    ensure!(layer % period == period - 1, "invalid attention layer");
                    (self.num_key_value_heads, self.head_dim)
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
        let config = std::fs::read(root.join("config.json"))?;
        let tokenizer = std::fs::read(root.join("tokenizer.json"))?;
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
        period: u64,
        recurrent: &RecurrentSpec,
    ) -> Result<Value> {
        let layouts = input["layouts"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing recurrent layouts"))?;
        let linear_layers = (self.num_hidden_layers - self.num_hidden_layers / period) as usize;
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
                    && layer % period != period - 1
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
            Some("memory_profile") if matches!(self.prefix, PrefixProtocol::StockAttention) => {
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
                LayerSchedule::LinearAndFull { period, recurrent } => {
                    self.handle_recurrent_layout(input, period, &recurrent)
                }
                _ => anyhow::bail!("unsupported {} operation", self.id),
            },
            Some("seed_needed") if matches!(self.schedule, LayerSchedule::LinearAndFull { .. }) => {
                Self::handle_seed_needed(input)
            }
            Some("seed_plan") if matches!(self.schedule, LayerSchedule::LinearAndFull { .. }) => {
                Self::handle_seed_plan(input)
            }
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
