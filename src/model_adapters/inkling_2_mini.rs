//! Dedicated Inkling 2 Mini (Thinking Machines Lab looped MoE) native-memory adapter spec.
use super::base::{
    LayerSchedule, ModelSpec, MoeSpec, PrefixProtocol, RopeSpec, SharedKvSpec,
    define_model_adapter,
};

pub const INKLING2_PREFIX: PrefixProtocol = PrefixProtocol::ClosedSystemPrefix {
    start: "<|message_system|><|content_text|>",
    end: "<|end_message|>",
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "inkling-2-mini",
    model_types: &["inkling2_loop", "inkling2_loop_text"],
    num_hidden_layers: 24,
    hidden_size: 2304,
    num_attention_heads: 24,
    num_key_value_heads: 8,
    head_dim: 128,
    max_memory_positions: 2048,
    schedule: LayerSchedule::LoopedSlidingAndFull {
        period: 6,
        sliding_window: 1024,
        core_start: 6,
        core_end: 18,
        num_passes: 3,
        gate_rank: 64,
        sconv_kernel_size: 4,
    },
    rope: RopeSpec::RelativeLogScaling {
        d_rel: 16,
        rel_extent: 1024,
        log_scaling_n_floor: 8192,
        log_scaling_alpha: 0.1,
    },
    moe: MoeSpec::RoutedMoe {
        num_experts: 128,
        num_experts_per_tok: 8,
        num_shared_experts: 0,
    },
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: INKLING2_PREFIX,
};

define_model_adapter!(aimee_inkling_2_mini_adapter, SPEC);
