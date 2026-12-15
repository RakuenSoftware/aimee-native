//! Dedicated Gemma4 E2B native-memory adapter spec.
use super::base::{GEMMA4_BASE, LayerSchedule, ModelSpec, SharedKvSpec, define_model_adapter};

pub const SPEC: ModelSpec = ModelSpec {
    id: "gemma4-e2b",
    num_hidden_layers: 35,
    hidden_size: 1536,
    num_attention_heads: 8,
    num_key_value_heads: 1,
    schedule: LayerSchedule::gemma4(5, None),
    shared_kv: SharedKvSpec::gemma4_ple(20, true),
    ..GEMMA4_BASE
};

pub fn kv_source_layers() -> Vec<usize> {
    SPEC.kv_source_layers().expect("shared KV model")
}

define_model_adapter!(aimee_gemma4_e2b_adapter, SPEC);
