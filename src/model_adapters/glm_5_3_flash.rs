//! Dedicated GLM-5.3-Flash (45-layer hybrid KDA linear recurrent + sparse NoPE MLA MoE) adapter spec.
use super::base::{
    GLM_PREFIX, LayerSchedule, ModelSpec, MoeSpec, RecurrentSpec, RopeSpec, SharedKvSpec,
    define_model_adapter,
};

pub const GLM5_3_KDA: RecurrentSpec = RecurrentSpec {
    linear_num_key_heads: 64,
    linear_num_value_heads: 64,
    linear_key_head_dim: 128,
    linear_value_head_dim: 128,
    linear_conv_kernel_dim: 4,
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "glm-5.3-flash",
    model_types: &["glm5_next_text", "glm5_next"],
    num_hidden_layers: 45,
    hidden_size: 4096,
    num_attention_heads: 64,
    num_key_value_heads: 64,
    head_dim: 512,
    max_memory_positions: 2048,
    schedule: LayerSchedule::LinearAndSparseMla {
        period: 4,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        qk_nope_head_dim: 256,
        qk_rope_head_dim: 0,
        v_head_dim: 256,
        hc_mult: 4,
        index_n_heads: 32,
        index_head_dim: 128,
        index_topk: 2048,
        index_kpool: 4,
        recurrent: GLM5_3_KDA,
    },
    rope: RopeSpec::MlaNoPe,
    moe: MoeSpec::RoutedMoe {
        num_experts: 288,
        num_experts_per_tok: 8,
        num_shared_experts: 1,
    },
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: GLM_PREFIX,
};

define_model_adapter!(aimee_glm_5_3_flash_adapter, SPEC);
