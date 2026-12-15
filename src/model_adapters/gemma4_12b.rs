//! Dedicated Gemma4 12B native-memory adapter spec.
use super::base::{GEMMA4_BASE, LayerSchedule, ModelSpec, define_model_adapter};

pub const SPEC: ModelSpec = ModelSpec {
    id: "gemma4-12b",
    num_hidden_layers: 48,
    hidden_size: 3840,
    num_attention_heads: 16,
    num_key_value_heads: 8,
    schedule: LayerSchedule::gemma4(6, Some(1)),
    ..GEMMA4_BASE
};

define_model_adapter!(aimee_gemma4_12b_adapter, SPEC);
