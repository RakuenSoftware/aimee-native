//! Dedicated Qwen4-35B-A3B hybrid MoE native-memory adapter spec.
use super::base::{
    LayerSchedule, ModelSpec, MoeSpec, QWEN_GDN_BASE, QWEN_HYBRID_BASE, define_model_adapter,
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "qwen4-35b-a3b",
    model_types: &["qwen4_moe_text", "qwen4_exp_text"],
    num_hidden_layers: 40,
    hidden_size: 2048,
    num_attention_heads: 16,
    num_key_value_heads: 2,
    schedule: LayerSchedule::qwen_hybrid(QWEN_GDN_BASE),
    moe: MoeSpec::ExpertsOnly { num_experts: 256 },
    ..QWEN_HYBRID_BASE
};

define_model_adapter!(aimee_qwen4_35b_a3b_adapter, SPEC);
