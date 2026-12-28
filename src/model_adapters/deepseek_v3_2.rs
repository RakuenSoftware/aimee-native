//! Dedicated DeepSeek-V3.2 (MLA + DeepSeek Sparse Attention Lightning Indexer) native-memory adapter spec.
use super::base::{
    DEEPSEEK_PREFIX, LayerSchedule, ModelSpec, MoeSpec, RopeSpec, SharedKvSpec,
    define_model_adapter,
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "deepseek-v3.2",
    model_types: &["deepseek_v32"],
    num_hidden_layers: 61,
    hidden_size: 7168,
    num_attention_heads: 128,
    num_key_value_heads: 128,
    head_dim: 576,
    max_memory_positions: 2048,
    schedule: LayerSchedule::MultiHeadLatent {
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        qk_rope_head_dim: 64,
        qk_nope_head_dim: Some(128),
        v_head_dim: Some(128),
        o_lora_rank: None,
        hc_mult: None,
        index_n_heads: Some(64),
        index_head_dim: Some(128),
        index_topk: Some(2048),
    },
    rope: RopeSpec::Yarn {
        theta: 10000.0,
        factor: 40.0,
        original_max_position_embeddings: 4096,
    },
    moe: MoeSpec::RoutedMoe {
        num_experts: 256,
        num_experts_per_tok: 8,
        num_shared_experts: 1,
    },
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: DEEPSEEK_PREFIX,
};

define_model_adapter!(aimee_deepseek_v3_2_adapter, SPEC);
