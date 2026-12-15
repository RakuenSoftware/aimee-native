const SELECTED_ADAPTER_COUNT: usize = cfg!(feature = "adapter-gemma4-12b") as usize
    + cfg!(feature = "adapter-gemma4-26b") as usize
    + cfg!(feature = "adapter-qwen3-8-27b") as usize
    + cfg!(feature = "adapter-qwen4-35b-a3b") as usize
    + cfg!(feature = "adapter-gemma4-e2b") as usize
    + cfg!(feature = "adapter-gemma4-e4b") as usize;
#[allow(clippy::absurd_extreme_comparisons)]
const _: () = assert!(
    SELECTED_ADAPTER_COUNT <= 1,
    "A release library contains at most one model adapter"
);

mod abi;
pub mod base;
mod publication;

#[cfg(any(feature="adapter-gemma4-12b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b"))))]
pub mod gemma4_12b;
#[cfg(any(feature="adapter-gemma4-26b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b"))))]
pub mod gemma4_26b;
#[cfg(any(feature="adapter-qwen3-8-27b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b"))))]
pub mod qwen3_8_27b;
#[cfg(any(feature="adapter-qwen4-35b-a3b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b"))))]
pub mod qwen4_35b_a3b;
#[cfg(any(feature="adapter-gemma4-e2b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b"))))]
pub mod gemma4_e2b;
#[cfg(any(feature="adapter-gemma4-e4b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b"))))]
pub mod gemma4_e4b;
#[cfg(all(test,not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b"))))]
mod tests {
    use super::*;
    use serde_json::{Value,json};
    fn config(name: &str) -> Value {
        serde_json::from_slice(&std::fs::read(format!("distribution/vllm/tests/model_configs/{name}.json")).unwrap()).unwrap()
    }
    #[test]
    fn qwen_closed_prefix_rendering_does_not_require_a_user_query() {
        let mut input=json!({"config":config("qwen3-8-27b"),"op":"render_prefix","context":"  Instructions.  ","facts":["Approved fact.","Another fact."]});
        let prefix=qwen3_8_27b::request(&input).unwrap()["text"].as_str().unwrap().to_owned();
        assert_eq!(prefix,"<|im_start|>system\nInstructions.\n\nAuthoritative memory:\nApproved fact.\nAnother fact.<|im_end|>\n");
        input["op"]=json!("validate_prefix_text");input["text"]=json!(prefix);
        qwen3_8_27b::request(&input).unwrap();
        input["text"]=json!("<|im_start|>system\nInstructions.");assert!(qwen3_8_27b::request(&input).is_err());
        input["op"]=json!("render_prefix");input["facts"]=json!([]);assert!(qwen3_8_27b::request(&input).is_err());
    }
    #[test]
    fn each_adapter_accepts_only_its_model() {
        let models=[config("gemma4-12b"),config("gemma4-26b"),config("qwen3-8-27b"),config("qwen4-35b-a3b"),config("gemma4-e2b"),config("gemma4-e4b")];
        let validators:[fn(&Value)->anyhow::Result<()>;6]=[gemma4_12b::validate,gemma4_26b::validate,qwen3_8_27b::validate,qwen4_35b_a3b::validate,gemma4_e2b::validate,gemma4_e4b::validate];
        for (i,validate) in validators.iter().enumerate() { for (j,c) in models.iter().enumerate() { assert_eq!(validate(c).is_ok(),i==j); } }
    }
    #[test]
    fn each_adapter_maps_prefill_decode_and_mixed_requests_without_mutation() {
        for (name,request) in [("gemma4-12b",gemma4_12b::request as fn(&Value)->anyhow::Result<Value>),("gemma4-26b",gemma4_26b::request),("qwen3-8-27b",qwen3_8_27b::request),("qwen4-35b-a3b",qwen4_35b_a3b::request)] {
            let input=json!({"config":config(name),"op":"positions","positions":[[0,1,40,41,42]],"ranges":[[0,2,82],[2,5,0]]});
            assert_eq!(request(&input).unwrap(),json!([[82,83,40,41,42]]));
            assert_eq!(input["positions"],json!([[0,1,40,41,42]]));
            let decode=json!({"config":config(name),"op":"positions","positions":[[120],[120],[120]],"ranges":[[0,1,82]]});
            assert_eq!(request(&decode).unwrap(),json!([[202],[202],[202]]));
            for ranges in [json!([[1,5,82]]),json!([[0,2,82]]),json!([[0,5,-1]]),json!([[0,5,4096]])] {
                let mut invalid=input.clone();invalid["ranges"]=ranges;assert!(request(&invalid).is_err());
            }
        }
    }
    #[test]
    fn dedicated_memory_geometry_rejects_cross_model_and_partial_banks() {
        for (name,request,layers,global_heads) in [("gemma4-12b",gemma4_12b::request as fn(&Value)->anyhow::Result<Value>,48,1),("gemma4-26b",gemma4_26b::request,30,2),("qwen3-8-27b",qwen3_8_27b::request,64,4),("qwen4-35b-a3b",qwen4_35b_a3b::request,40,2)] {
            let qwen=name.starts_with("qwen");
            let segments:Vec<_>=(0..layers).filter(|i| !qwen || i%4==3).flat_map(|i| [false,true].map(move |value| json!({"layer":i,"value":value,"heads":if qwen || i%6==5 {global_heads}else{8},"width":if qwen || i%6!=5 {256}else{512},"positions":82}))).collect();
            let input=json!({"config":config(name),"op":"segments","positions":82,"segments":segments});
            request(&input).unwrap();
            let mut invalid=input.clone();invalid["segments"][0]["heads"]=json!(3);assert!(request(&invalid).is_err());
            let mut invalid=input.clone();invalid["segments"].as_array_mut().unwrap().pop();assert!(request(&invalid).is_err());
            let mut invalid=input.clone();invalid["segments"][1]=invalid["segments"][0].clone();assert!(request(&invalid).is_err());
        }
    }
    #[test]
    fn qwen4_prefix_and_recurrent_layout_validate_strictly() {
        let cfg = config("qwen4-35b-a3b");
        let desc = qwen4_35b_a3b::request(&json!({"config":cfg,"op":"describe"})).unwrap();
        assert_eq!(desc["adapter"], "qwen4-35b-a3b");
        assert_eq!(desc["recurrent"], true);
        assert_eq!(desc["layers"], 40);
        let mut input = json!({"config":cfg,"op":"render_prefix","context":"  Instructions.  ","facts":["Approved fact."]});
        let prefix = qwen4_35b_a3b::request(&input).unwrap()["text"].as_str().unwrap().to_owned();
        assert_eq!(prefix, "<|im_start|>system\nInstructions.\n\nAuthoritative memory:\nApproved fact.<|im_end|>\n");
        input["op"] = json!("validate_prefix_text");
        input["text"] = json!(prefix);
        qwen4_35b_a3b::request(&input).unwrap();
        let mut layouts = Vec::new();
        let mut offset = 0u64;
        for layer in 0..40u64 {
            if layer % 4 == 3 { continue; }
            layouts.push(json!({"layer":layer,"part":"conv","dtype":"bf16","shape":[1,8192,4],"bytes":65536,"offset":offset}));
            offset += 65536;
            layouts.push(json!({"layer":layer,"part":"recurrent","dtype":"f32","shape":[1,32,128,128],"bytes":2097152,"offset":offset}));
            offset += 2097152;
        }
        assert_eq!(layouts.len(), 60);
        qwen4_35b_a3b::request(&json!({"config":cfg,"op":"recurrent_layout","layouts":layouts,"bytes":offset})).unwrap();
        let mut bad = layouts.clone();
        bad.pop();
        assert!(qwen4_35b_a3b::request(&json!({"config":cfg,"op":"recurrent_layout","layouts":bad,"bytes":offset})).is_err());
    }
    #[test]
    fn small_adapters_reject_all_other_models_and_changed_architecture() {
        let names=["gemma4-12b","gemma4-26b","qwen3-8-27b","gemma4-e2b","gemma4-e4b"];
        for (target,validate) in [("gemma4-e2b",gemma4_e2b::validate as fn(&Value)->anyhow::Result<()>),("gemma4-e4b",gemma4_e4b::validate)] {
            for name in names { assert_eq!(validate(&config(name)).is_ok(),name==target,"{target} admitted {name}"); }
            for key in ["num_kv_shared_layers","hidden_size_per_layer_input","sliding_window","num_key_value_heads"] {
                let mut bad=config(target); bad["text_config"][key]=json!(999); assert!(validate(&bad).is_err(),"changed {key} admitted");
            }
        }
    }
    #[test]
    fn small_adapters_validate_complete_banks_and_shared_layer_sources() {
        for (name,request,layers,heads,period,sources) in [("gemma4-e2b",gemma4_e2b::request as fn(&Value)->anyhow::Result<Value>,35,1,5,gemma4_e2b::kv_source_layers()),("gemma4-e4b",gemma4_e4b::request,42,2,6,gemma4_e4b::kv_source_layers())] {
            let c=config(name); let types=c["text_config"]["layer_types"].as_array().unwrap();
            let shared=c["text_config"]["num_kv_shared_layers"].as_u64().unwrap() as usize;
            for (layer,source) in sources.into_iter().enumerate() {
                assert!(source<layers-shared || source==layer); assert_eq!(types[layer],types[source]);
                if layer<layers-shared {assert_eq!(source,layer);}
            }
            let segments:Vec<_>=(0..layers).flat_map(|i| [false,true].map(move |value|json!({"layer":i,"value":value,"heads":heads,"width":if i%period==period-1 {512}else{256},"positions":82}))).collect();
            let input=json!({"config":c,"op":"segments","positions":82,"segments":segments}); request(&input).unwrap();
            for bad in ["heads","width","positions"] {let mut invalid=input.clone();invalid["segments"][0][bad]=json!(999); assert!(request(&invalid).is_err());}
            let mut invalid=input.clone();invalid["segments"][1]=invalid["segments"][0].clone();assert!(request(&invalid).is_err());
            let mut invalid=input.clone();invalid["segments"].as_array_mut().unwrap().pop();assert!(request(&invalid).is_err());
            assert_eq!(request(&json!({"config":config(name),"op":"positions","positions":[[0,1,10]],"ranges":[[0,2,82],[2,3,0]]})).unwrap(),json!([[82,83,10]]));
        }
    }

    #[test]
    fn memory_profile_and_publish_enforce_gemma4_bindings() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let cfg_bytes = std::fs::read("distribution/vllm/tests/model_configs/gemma4-12b.json").unwrap();
        let tok_bytes = b"{}";
        std::fs::write(dir.path().join("config.json"), &cfg_bytes).unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), tok_bytes).unwrap();
        let cfg: Value = serde_json::from_slice(&cfg_bytes).unwrap();
        let versions = json!({"vllm": "0.30.0", "torch": "2.13.0", "triton": "3.7.1"});
        let weights = "a".repeat(64);
        let profile = json!({
            "adapter": "gemma4-12b",
            "positioning": "native-prefix-absolute-v1",
            "model_config_sha256": format!("{:x}", Sha256::digest(&cfg_bytes)),
            "tokenizer_sha256": format!("{:x}", Sha256::digest(tok_bytes)),
            "weights_sha256": weights,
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
        gemma4_12b::request(&req).unwrap();
        let mut tampered = req.clone();
        tampered["profile"]["weight_profile"] = json!("Q8_0");
        assert!(gemma4_12b::request(&tampered).is_err());
        // Qwen hybrid adapters do not accept stock Gemma memory_profile op.
        let mut qwen_req = req;
        qwen_req["config"] = config("qwen4-35b-a3b");
        assert!(qwen4_35b_a3b::request(&qwen_req).is_err());
    }

    #[test]
    fn qwen_hybrid_seed_plan_rejects_aliasing_and_out_of_bounds_for_both_models() {
        for (name, request) in [
            ("qwen3-8-27b", qwen3_8_27b::request as fn(&Value) -> anyhow::Result<Value>),
            ("qwen4-35b-a3b", qwen4_35b_a3b::request),
        ] {
            let cfg = config(name);
            let rows = json!([[false, 0, 3], [true, 0, 1], [true, 40, 2]]);
            assert_eq!(request(&json!({"config": cfg, "op": "seed_needed", "requests": rows})).unwrap(), json!(true));
            assert_eq!(request(&json!({"config": cfg, "op": "seed_plan", "requests": rows, "capacity": 4})).unwrap(), json!([1]));
            assert!(request(&json!({"config": cfg, "op": "seed_plan", "requests": [[true, 0, 1], [true, 0, 1]], "capacity": 4})).is_err());
            assert!(request(&json!({"config": cfg, "op": "seed_plan", "requests": [[true, 0, 4]], "capacity": 4})).is_err());
        }
        // Attention-only Gemma4 rejects recurrent seed_plan op.
        assert!(gemma4_12b::request(&json!({"config": config("gemma4-12b"), "op": "seed_plan", "requests": [], "capacity": 4})).is_err());
    }
}
