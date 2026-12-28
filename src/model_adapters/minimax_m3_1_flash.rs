//! Dedicated MiniMax-M3.1-Flash (60-layer MSA sparse-block GQA MoE) native-memory adapter spec.
use super::base::{
    MINIMAX_PREFIX, LayerSchedule, ModelSpec, MoeSpec, RopeSpec, SharedKvSpec,
    define_model_adapter,
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "minimax-m3.1-flash",
    model_types: &["minimax_m3_vl", "minimax_m3_sparse", "minimax_m3_text"],
    num_hidden_layers: 60,
    hidden_size: 6144,
    num_attention_heads: 64,
    num_key_value_heads: 4,
    head_dim: 128,
    max_memory_positions: 2048,
    schedule: LayerSchedule::SparseBlockGqa {
        sparse_block_size: 128,
        sparse_topk_blocks: 16,
        sparse_index_dim: Some(128),
        sparse_num_index_heads: Some(4),
    },
    rope: RopeSpec::PartialRotary {
        theta: 10000000.0,
        rotary_dim: 64,
        partial_rotary_factor: 0.5,
    },
    moe: MoeSpec::LocalRoutedMoe {
        num_experts: 128,
        num_experts_per_tok: 4,
        num_shared_experts: 1,
    },
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: MINIMAX_PREFIX,
};

define_model_adapter!(aimee_minimax_m3_1_flash_adapter, SPEC);
