//! Dedicated Gemma4 E4B native-memory adapter spec.
use super::base::{GEMMA4_BASE, LayerSchedule, ModelSpec, SharedKvSpec, define_model_adapter};

pub const SPEC: ModelSpec = ModelSpec {
    id: "gemma4-e4b",
    num_hidden_layers: 42,
    hidden_size: 2560,
    num_attention_heads: 8,
    num_key_value_heads: 2,
    schedule: LayerSchedule::gemma4(6, None),
    shared_kv: SharedKvSpec::gemma4_ple(18, false),
    ..GEMMA4_BASE
};

pub fn kv_source_layers() -> Vec<usize> {
    SPEC.kv_source_layers().expect("shared KV model")
}

define_model_adapter!(aimee_gemma4_e4b_adapter, SPEC);
