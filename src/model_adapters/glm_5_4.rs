//! Dedicated GLM-5.4 (78 physical / 106 logical looped MLA + DSA MoE) native-memory adapter spec.
use super::base::{
    GLM_PREFIX, LayerSchedule, ModelSpec, MoeSpec, RopeSpec, SharedKvSpec, define_model_adapter,
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "glm-5.4",
    model_types: &["glm_loop_text", "glm_loop"],
    num_hidden_layers: 78,
    hidden_size: 6144,
    num_attention_heads: 64,
    num_key_value_heads: 64,
    head_dim: 576,
    max_memory_positions: 2048,
    schedule: LayerSchedule::LoopedMultiHeadLatent {
        prelude_layers: 26,
        loop_layers: 28,
        loop_cycles: 2,
        coda_layers: 24,
        loop_swa_window: 128,
        kv_lora_rank: 512,
        q_lora_rank: 2048,
        qk_nope_head_dim: 192,
        qk_rope_head_dim: 64,
        v_head_dim: 256,
        index_n_heads: 32,
        index_head_dim: 128,
        index_topk: 2048,
    },
    rope: RopeSpec::Single {
        rope_type: "default",
        theta: 8000000.0,
        partial_rotary_factor: 1.0,
    },
    moe: MoeSpec::RoutedMoe {
        num_experts: 256,
        num_experts_per_tok: 8,
        num_shared_experts: 1,
    },
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: GLM_PREFIX,
};

define_model_adapter!(aimee_glm_5_4_adapter, SPEC);
