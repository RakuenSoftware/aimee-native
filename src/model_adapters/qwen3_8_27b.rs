//! Dedicated Qwen 3.8 27B hybrid native-memory adapter spec.
use super::base::{
    LayerSchedule, ModelSpec, QWEN_GDN_BASE, QWEN_HYBRID_BASE, RecurrentSpec, define_model_adapter,
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "qwen3-8-27b",
    num_hidden_layers: 64,
    hidden_size: 5120,
    num_attention_heads: 24,
    num_key_value_heads: 4,
    schedule: LayerSchedule::qwen_hybrid(RecurrentSpec {
        linear_num_value_heads: 48,
        ..QWEN_GDN_BASE
    }),
    ..QWEN_HYBRID_BASE
};

define_model_adapter!(aimee_qwen3_8_27b_adapter, SPEC);
