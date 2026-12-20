//! Dedicated NemoChonk Nano 95B A7B (Mistral 5 Nano) hybrid MoE native-memory adapter spec.
use super::base::{
    LayerSchedule, ModelSpec, MoeSpec, PrefixProtocol, RecurrentSpec, RopeSpec, SharedKvSpec,
    define_model_adapter,
};

pub const NEMOCHONK_NANO_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

pub const NEMOCHONK_GDP_SPEC: RecurrentSpec = RecurrentSpec {
    linear_num_key_heads: 24,
    linear_num_value_heads: 24,
    linear_key_head_dim: 128,
    linear_value_head_dim: 64,
    linear_conv_kernel_dim: 4,
};

pub const NEMOCHONK_PREFIX: PrefixProtocol = PrefixProtocol::ClosedSystemPrefix {
    start: "[SYSTEM_PROMPT]",
    end: "[/SYSTEM_PROMPT]",
};

pub const SPEC: ModelSpec = ModelSpec {
    id: "nemochonk-nano-95b",
    model_types: &["nemochonk", "nemochonk_text", "mistral5", "mistral5_text"],
    num_hidden_layers: 72,
    hidden_size: 3072,
    num_attention_heads: 16,
    num_key_value_heads: 1,
    head_dim: 256,
    max_memory_positions: 2048,
    schedule: LayerSchedule::HybridPattern {
        pattern: NEMOCHONK_NANO_PATTERN,
        recurrent: NEMOCHONK_GDP_SPEC,
    },
    rope: RopeSpec::NoPe { rope_theta: 10000.0 },
    moe: MoeSpec::NestedMoe { num_experts: 512 },
    shared_kv: SharedKvSpec::NotApplicable,
    prefix: NEMOCHONK_PREFIX,
};

define_model_adapter!(aimee_nemochonk_nano_95b_adapter, SPEC);
