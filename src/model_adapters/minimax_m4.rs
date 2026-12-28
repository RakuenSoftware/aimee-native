//! Dedicated MiniMax-M4 (68-layer MSA2 sparse-block MQA/GQA MoE) native-memory adapter spec.
use super::base::{
    MINIMAX_PREFIX, LayerSchedule, ModelSpec, MoeSpec, RopeSpec, SharedKvSpec,
    define_model_adapter,
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "minimax-m4",
    model_types: &["minimax_m4", "minimax_m4_vl", "minimax_m4_text"],
    num_hidden_layers: 68,
    hidden_size: 7168,
    num_attention_heads: 128,
    num_key_value_heads: 1,
    head_dim: 256,
    max_memory_positions: 2048,
    schedule: LayerSchedule::SparseBlockGqa {
        sparse_block_size: 128,
        sparse_topk_blocks: 16,
        sparse_index_dim: None,
        sparse_num_index_heads: None,
    },
    rope: RopeSpec::PartialRotary {
        theta: 10000000.0,
        rotary_dim: 64,
        partial_rotary_factor: 0.25,
    },
    moe: MoeSpec::LocalRoutedMoe {
        num_experts: 384,
        num_experts_per_tok: 4,
        num_shared_experts: 1,
    },
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: MINIMAX_PREFIX,
};

define_model_adapter!(aimee_minimax_m4_adapter, SPEC);
