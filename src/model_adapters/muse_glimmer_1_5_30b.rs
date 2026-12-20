//! Dedicated Muse Glimmer 1.5 30B native-memory adapter spec.
use super::base::{
    LayerSchedule, ModelSpec, MoeSpec, PrefixProtocol, RopeSpec, SharedKvSpec,
    define_model_adapter,
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "muse-glimmer-1.5-30b",
    model_types: &["muse_glimmer_text", "muse_glimmer"],
    num_hidden_layers: 52,
    hidden_size: 6656,
    num_attention_heads: 32,
    num_key_value_heads: 2,
    head_dim: 128,
    max_memory_positions: 2048,
    schedule: LayerSchedule::SlidingAndFullUniform {
        period: 4,
        sliding_window: 2048,
    },
    rope: RopeSpec::PerLayerNoPe {
        rope_type: "default",
        theta: 500000.0,
        period: 4,
    },
    moe: MoeSpec::None,
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: PrefixProtocol::StockAttention,
};

define_model_adapter!(aimee_muse_glimmer_1_5_30b_adapter, SPEC);
