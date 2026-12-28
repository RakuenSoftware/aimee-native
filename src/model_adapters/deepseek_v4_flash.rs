//! Dedicated DeepSeek-V4-Flash (43-layer MLA + DSA + HC MoE) native-memory adapter spec.
use super::base::{
    DEEPSEEK_PREFIX, LayerSchedule, ModelSpec, MoeSpec, RopeSpec, SharedKvSpec,
    define_model_adapter,
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "deepseek-v4-flash",
    model_types: &["deepseek_v4"],
    num_hidden_layers: 43,
    hidden_size: 7168,
    num_attention_heads: 64,
    num_key_value_heads: 1,
    head_dim: 576,
    max_memory_positions: 2048,
    schedule: LayerSchedule::MultiHeadLatent {
        kv_lora_rank: 512,
        q_lora_rank: 1024,
        qk_rope_head_dim: 64,
        qk_nope_head_dim: None,
        v_head_dim: None,
        o_lora_rank: Some(1024),
        hc_mult: Some(4),
        index_n_heads: Some(64),
        index_head_dim: Some(128),
        index_topk: Some(1024),
    },
    rope: RopeSpec::Yarn {
        theta: 10000.0,
        factor: 16.0,
        original_max_position_embeddings: 65536,
    },
    moe: MoeSpec::RoutedMoe {
        num_experts: 256,
        num_experts_per_tok: 6,
        num_shared_experts: 1,
    },
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: DEEPSEEK_PREFIX,
};

define_model_adapter!(aimee_deepseek_v4_flash_adapter, SPEC);
