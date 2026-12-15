//! Dedicated Gemma4 26B A4B native-memory adapter spec.
use super::base::{GEMMA4_BASE, LayerSchedule, ModelSpec, MoeSpec, define_model_adapter};

pub const SPEC: ModelSpec = ModelSpec {
    id: "gemma4-26b",
    num_hidden_layers: 30,
    hidden_size: 2816,
    num_attention_heads: 16,
    num_key_value_heads: 8,
    schedule: LayerSchedule::gemma4(6, Some(2)),
    moe: MoeSpec::GatedMoe { num_experts: 128 },
    ..GEMMA4_BASE
};

define_model_adapter!(aimee_gemma4_26b_adapter, SPEC);
