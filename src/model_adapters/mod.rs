mod abi;
pub mod base;
mod publication;

macro_rules! declare_adapters {
    ($(($mod_name:ident, $feature:literal)),* $(,)?) => {
        $(
            #[cfg(any(feature = $feature, not(single_adapter)))]
            pub mod $mod_name;
        )*

        #[cfg(not(single_adapter))]
        pub const ALL_ADAPTERS: &[(
            &base::ModelSpec,
            fn(&serde_json::Value) -> anyhow::Result<()>,
            fn(&serde_json::Value) -> anyhow::Result<serde_json::Value>,
        )] = &[
            $( (&$mod_name::SPEC, $mod_name::validate, $mod_name::request), )*
        ];
    };
}

declare_adapters!(
    (gemma4_12b, "adapter-gemma4-12b"),
    (gemma4_26b, "adapter-gemma4-26b"),
    (qwen3_8_27b, "adapter-qwen3-8-27b"),
    (qwen4_35b_a3b, "adapter-qwen4-35b-a3b"),
    (gemma4_e2b, "adapter-gemma4-e2b"),
    (gemma4_e4b, "adapter-gemma4-e4b"),
);

#[cfg(all(test, not(single_adapter)))]
mod tests {
    use super::base::{LayerSchedule, ModelSpec, PrefixProtocol, SharedKvSpec};
    use super::*;
    use serde_json::{Value, json};

    fn config(name: &str) -> Value {
        serde_json::from_slice(
            &std::fs::read(format!("distribution/vllm/tests/model_configs/{name}.json")).unwrap(),
        )
        .unwrap()
    }

    fn expected_segments(spec: &ModelSpec, positions: u64) -> Vec<Value> {
        let mut segments = Vec::new();
        for layer in 0..spec.num_hidden_layers {
            let (heads, width) = match spec.schedule {
                LayerSchedule::SlidingAndFull {
                    period,
                    global_head_dim,
                    global_kv_heads,
                } => {
                    let global = layer % period == period - 1;
                    let heads = if global {
                        global_kv_heads.unwrap_or(spec.num_key_value_heads)
                    } else {
                        spec.num_key_value_heads
                    };
                    let width = if global { global_head_dim } else { spec.head_dim };
                    (heads, width)
                }
                LayerSchedule::LinearAndFull { period, .. } => {
                    if layer % period != period - 1 {
                        continue;
                    }
                    (spec.num_key_value_heads, spec.head_dim)
                }
            };
            for value in [false, true] {
                segments.push(json!({
                    "layer": layer,
                    "value": value,
                    "heads": heads,
                    "width": width,
                    "positions": positions,
                }));
            }
        }
        segments
    }

    #[test]
    fn closed_system_prefix_adapters_render_and_validate_without_user_query() {
        for &(spec, _, request) in ALL_ADAPTERS {
            let PrefixProtocol::ClosedSystemPrefix { start, end } = spec.prefix else {
                continue;
            };
            let mut input = json!({
                "config": config(spec.id),
                "op": "render_prefix",
                "context": "  Instructions.  ",
                "facts": ["Approved fact.", "Another fact."],
            });
            let prefix = request(&input).unwrap()["text"].as_str().unwrap().to_owned();
            assert_eq!(
                prefix,
                format!("{start}Instructions.\n\nAuthoritative memory:\nApproved fact.\nAnother fact.{end}")
            );
            input["op"] = json!("validate_prefix_text");
            input["text"] = json!(prefix);
            request(&input).unwrap();
            input["text"] = json!(format!("{start}Instructions."));
            assert!(request(&input).is_err());
            input["op"] = json!("render_prefix");
            input["facts"] = json!([]);
            assert!(request(&input).is_err());
        }
    }

    #[test]
    fn each_adapter_accepts_only_its_model() {
        let configs: Vec<Value> = ALL_ADAPTERS.iter().map(|(s, _, _)| config(s.id)).collect();
        for (i, &(spec, validate, _)) in ALL_ADAPTERS.iter().enumerate() {
            for (j, cfg) in configs.iter().enumerate() {
                assert_eq!(
                    validate(cfg).is_ok(),
                    i == j,
                    "{} validation mismatch against {}",
                    spec.id,
                    ALL_ADAPTERS[j].0.id
                );
            }
        }
    }

    #[test]
    fn each_adapter_maps_prefill_decode_and_mixed_requests_without_mutation() {
        for &(spec, _, request) in ALL_ADAPTERS {
            let cfg = config(spec.id);
            let input = json!({"config": cfg, "op": "positions", "positions": [[0,1,40,41,42]], "ranges": [[0,2,82],[2,5,0]]});
            assert_eq!(request(&input).unwrap(), json!([[82, 83, 40, 41, 42]]));
            assert_eq!(input["positions"], json!([[0, 1, 40, 41, 42]]));
            let decode = json!({"config": config(spec.id), "op": "positions", "positions": [[120],[120],[120]], "ranges": [[0,1,82]]});
            assert_eq!(request(&decode).unwrap(), json!([[202], [202], [202]]));
            for ranges in [
                json!([[1, 5, 82]]),
                json!([[0, 2, 82]]),
                json!([[0, 5, -1]]),
                json!([[0, 5, 4096]]),
            ] {
                let mut invalid = input.clone();
                invalid["ranges"] = ranges;
                assert!(request(&invalid).is_err());
            }
        }
    }

    #[test]
    fn dedicated_memory_geometry_rejects_cross_model_and_partial_banks() {
        for &(spec, _, request) in ALL_ADAPTERS {
            let input = json!({
                "config": config(spec.id),
                "op": "segments",
                "positions": 82,
                "segments": expected_segments(spec, 82),
            });
            request(&input).unwrap();
            for bad_field in ["heads", "width", "positions"] {
                let mut invalid = input.clone();
                invalid["segments"][0][bad_field] = json!(999);
                assert!(request(&invalid).is_err(), "{}: accepted bad {bad_field}", spec.id);
            }
            let mut missing = input.clone();
            missing["segments"].as_array_mut().unwrap().pop();
            assert!(request(&missing).is_err());
            let mut dup = input.clone();
            dup["segments"][1] = dup["segments"][0].clone();
            assert!(request(&dup).is_err());
        }
    }

    #[test]
    fn recurrent_adapters_validate_layout_and_seed_plan_strictly() {
        for &(spec, _, request) in ALL_ADAPTERS {
            let cfg = config(spec.id);
            let desc = request(&json!({"config": cfg, "op": "describe"})).unwrap();
            assert_eq!(desc["adapter"], spec.id);
            assert_eq!(desc["layers"], spec.num_hidden_layers);

            let LayerSchedule::LinearAndFull { period, recurrent } = spec.schedule else {
                assert_eq!(desc["recurrent"], false);
                assert!(request(&json!({"config": cfg, "op": "seed_plan", "requests": [], "capacity": 4})).is_err());
                continue;
            };
            assert_eq!(desc["recurrent"], true);

            let mut layouts = Vec::new();
            let mut offset = 0u64;
            for layer in 0..spec.num_hidden_layers {
                if layer % period == period - 1 {
                    continue;
                }
                let conv_bytes = recurrent.conv_bytes();
                layouts.push(json!({
                    "layer": layer,
                    "part": "conv",
                    "dtype": "bf16",
                    "shape": [1, recurrent.conv_channels(), recurrent.linear_conv_kernel_dim],
                    "bytes": conv_bytes,
                    "offset": offset,
                }));
                offset += conv_bytes;
                let rec_bytes = recurrent.recurrent_bytes();
                layouts.push(json!({
                    "layer": layer,
                    "part": "recurrent",
                    "dtype": "f32",
                    "shape": [1, recurrent.linear_num_value_heads, recurrent.linear_key_head_dim, recurrent.linear_value_head_dim],
                    "bytes": rec_bytes,
                    "offset": offset,
                }));
                offset += rec_bytes;
            }
            request(&json!({"config": cfg, "op": "recurrent_layout", "layouts": layouts, "bytes": offset})).unwrap();
            let mut bad = layouts.clone();
            bad.pop();
            assert!(request(&json!({"config": cfg, "op": "recurrent_layout", "layouts": bad, "bytes": offset})).is_err());

            let rows = json!([[false, 0, 3], [true, 0, 1], [true, 40, 2]]);
            assert_eq!(request(&json!({"config": cfg, "op": "seed_needed", "requests": rows})).unwrap(), json!(true));
            assert_eq!(request(&json!({"config": cfg, "op": "seed_plan", "requests": rows, "capacity": 4})).unwrap(), json!([1]));
            assert!(request(&json!({"config": cfg, "op": "seed_plan", "requests": [[true, 0, 1], [true, 0, 1]], "capacity": 4})).is_err());
            assert!(request(&json!({"config": cfg, "op": "seed_plan", "requests": [[true, 0, 4]], "capacity": 4})).is_err());
        }
    }

    #[test]
    fn shared_kv_adapters_reject_changed_architecture_and_map_sources() {
        for &(spec, validate, _) in ALL_ADAPTERS {
            let SharedKvSpec::Shared { num_kv_shared_layers, .. } = spec.shared_kv else {
                continue;
            };
            for key in [
                "num_kv_shared_layers",
                "hidden_size_per_layer_input",
                "sliding_window",
                "num_key_value_heads",
            ] {
                let mut bad = config(spec.id);
                bad["text_config"][key] = json!(999);
                assert!(validate(&bad).is_err(), "{}: changed {key} admitted", spec.id);
            }
            let c = config(spec.id);
            let types = c["text_config"]["layer_types"].as_array().unwrap();
            let layers = spec.num_hidden_layers as usize;
            let shared = num_kv_shared_layers as usize;
            for (layer, source) in spec.kv_source_layers().unwrap().into_iter().enumerate() {
                assert!(source < layers - shared || source == layer);
                assert_eq!(types[layer], types[source]);
                if layer < layers - shared {
                    assert_eq!(source, layer);
                }
            }
        }
    }

    #[test]
    fn memory_profile_enforces_bindings_for_stock_attention_adapters_only() {
        use sha2::{Digest, Sha256};
        let versions = json!({"vllm": "0.30.0", "torch": "2.13.0", "triton": "3.7.1"});
        for &(spec, _, request) in ALL_ADAPTERS {
            let dir = tempfile::tempdir().unwrap();
            let cfg_bytes = std::fs::read(format!("distribution/vllm/tests/model_configs/{}.json", spec.id)).unwrap();
            let tok_bytes = b"{}";
            std::fs::write(dir.path().join("config.json"), &cfg_bytes).unwrap();
            std::fs::write(dir.path().join("tokenizer.json"), tok_bytes).unwrap();
            let cfg: Value = serde_json::from_slice(&cfg_bytes).unwrap();
            let profile = json!({
                "adapter": spec.id,
                "positioning": "native-prefix-absolute-v1",
                "model_config_sha256": format!("{:x}", Sha256::digest(&cfg_bytes)),
                "tokenizer_sha256": format!("{:x}", Sha256::digest(tok_bytes)),
                "weights_sha256": "a".repeat(64),
                "weight_profile": "UD-Q4_K_XL",
                "versions": versions,
            });
            let req = json!({
                "config": cfg,
                "op": "memory_profile",
                "profile": profile,
                "model_root": dir.path().to_str().unwrap(),
                "weights_sha256": "a".repeat(64),
                "weight_profile": "UD-Q4_K_XL",
                "versions": versions,
            });
            match spec.prefix {
                PrefixProtocol::StockAttention => {
                    request(&req).unwrap();
                    let mut tampered = req.clone();
                    tampered["profile"]["weight_profile"] = json!("Q8_0");
                    assert!(request(&tampered).is_err());
                }
                PrefixProtocol::ClosedSystemPrefix { .. } => {
                    assert!(request(&req).is_err());
                }
            }
        }
    }
}
