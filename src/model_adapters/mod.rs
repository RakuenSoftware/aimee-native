const SELECTED_ADAPTER_COUNT: usize = cfg!(feature = "adapter-gemma4-12b") as usize
    + cfg!(feature = "adapter-gemma4-26b") as usize
    + cfg!(feature = "adapter-qwen3-8-27b") as usize
    + cfg!(feature = "adapter-qwen4-35b-a3b") as usize
    + cfg!(feature = "adapter-gemma4-e2b") as usize
    + cfg!(feature = "adapter-gemma4-e4b") as usize
    + cfg!(feature = "adapter-muse-glimmer-1-5-30b") as usize
    + cfg!(feature = "adapter-nemochonk-nano-95b") as usize
    + cfg!(feature = "adapter-inkling-2-mini") as usize
    + cfg!(feature = "adapter-deepseek-v3") as usize
    + cfg!(feature = "adapter-deepseek-v3-2") as usize
    + cfg!(feature = "adapter-deepseek-v4-flash") as usize
    + cfg!(feature = "adapter-deepseek-v4-pro") as usize
    + cfg!(feature = "adapter-minimax-m3-1-flash") as usize
    + cfg!(feature = "adapter-minimax-m4") as usize
    + cfg!(feature = "adapter-glm-5-3-flash") as usize
    + cfg!(feature = "adapter-glm-5-4") as usize;
#[allow(clippy::absurd_extreme_comparisons)]
const _: () = assert!(
    SELECTED_ADAPTER_COUNT <= 1,
    "A release library contains at most one model adapter"
);

mod abi;
pub mod base;
mod publication;

#[cfg(any(feature="adapter-gemma4-12b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod gemma4_12b;
#[cfg(any(feature="adapter-gemma4-26b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod gemma4_26b;
#[cfg(any(feature="adapter-qwen3-8-27b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod qwen3_8_27b;
#[cfg(any(feature="adapter-qwen4-35b-a3b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod qwen4_35b_a3b;
#[cfg(any(feature="adapter-gemma4-e2b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod gemma4_e2b;
#[cfg(any(feature="adapter-gemma4-e4b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod gemma4_e4b;
#[cfg(any(feature="adapter-muse-glimmer-1-5-30b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod muse_glimmer_1_5_30b;
#[cfg(any(feature="adapter-nemochonk-nano-95b", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod nemochonk_nano_95b;
#[cfg(any(feature="adapter-inkling-2-mini", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod inkling_2_mini;
#[cfg(any(feature="adapter-deepseek-v3", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod deepseek_v3;
#[cfg(any(feature="adapter-deepseek-v3-2", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod deepseek_v3_2;
#[cfg(any(feature="adapter-deepseek-v4-flash", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod deepseek_v4_flash;
#[cfg(any(feature="adapter-deepseek-v4-pro", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod deepseek_v4_pro;
#[cfg(any(feature="adapter-minimax-m3-1-flash", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod minimax_m3_1_flash;
#[cfg(any(feature="adapter-minimax-m4", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod minimax_m4;
#[cfg(any(feature="adapter-glm-5-3-flash", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod glm_5_3_flash;
#[cfg(any(feature="adapter-glm-5-4", not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
pub mod glm_5_4;

#[cfg(all(test,not(any(feature="adapter-gemma4-12b",feature="adapter-gemma4-26b",feature="adapter-qwen3-8-27b",feature="adapter-qwen4-35b-a3b",feature="adapter-gemma4-e2b",feature="adapter-gemma4-e4b",feature="adapter-muse-glimmer-1-5-30b",feature="adapter-nemochonk-nano-95b",feature="adapter-inkling-2-mini",feature="adapter-deepseek-v3",feature="adapter-deepseek-v3-2",feature="adapter-deepseek-v4-flash",feature="adapter-deepseek-v4-pro",feature="adapter-minimax-m3-1-flash",feature="adapter-minimax-m4",feature="adapter-glm-5-3-flash",feature="adapter-glm-5-4"))))]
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
        let models=[
            config("gemma4-12b"),
            config("gemma4-26b"),
            config("qwen3-8-27b"),
            config("qwen4-35b-a3b"),
            config("gemma4-e2b"),
            config("gemma4-e4b"),
            config("muse-glimmer-1.5-30b"),
            config("nemochonk-nano-95b"),
            config("inkling-2-mini"),
            config("deepseek-v3"),
            config("deepseek-v3.2"),
            config("deepseek-v4-flash"),
            config("deepseek-v4-pro"),
            config("minimax-m3.1-flash"),
            config("minimax-m4"),
            config("glm-5.3-flash"),
            config("glm-5.4"),
        ];
        let validators:[fn(&Value)->anyhow::Result<()>;17]=[
            gemma4_12b::validate,
            gemma4_26b::validate,
            qwen3_8_27b::validate,
            qwen4_35b_a3b::validate,
            gemma4_e2b::validate,
            gemma4_e4b::validate,
            muse_glimmer_1_5_30b::validate,
            nemochonk_nano_95b::validate,
            inkling_2_mini::validate,
            deepseek_v3::validate,
            deepseek_v3_2::validate,
            deepseek_v4_flash::validate,
            deepseek_v4_pro::validate,
            minimax_m3_1_flash::validate,
            minimax_m4::validate,
            glm_5_3_flash::validate,
            glm_5_4::validate,
        ];
        for (i,validate) in validators.iter().enumerate() {
            for (j,c) in models.iter().enumerate() {
                assert_eq!(validate(c).is_ok(),i==j,"validator {i} vs model {j}");
            }
        }
    }
    #[test]
    fn each_adapter_maps_prefill_decode_and_mixed_requests_without_mutation() {
        for (name,request) in [
            ("gemma4-12b",gemma4_12b::request as fn(&Value)->anyhow::Result<Value>),
            ("gemma4-26b",gemma4_26b::request),
            ("qwen3-8-27b",qwen3_8_27b::request),
            ("qwen4-35b-a3b",qwen4_35b_a3b::request),
            ("muse-glimmer-1.5-30b",muse_glimmer_1_5_30b::request),
            ("nemochonk-nano-95b",nemochonk_nano_95b::request),
            ("inkling-2-mini",inkling_2_mini::request),
            ("deepseek-v3",deepseek_v3::request),
            ("deepseek-v3.2",deepseek_v3_2::request),
            ("deepseek-v4-flash",deepseek_v4_flash::request),
            ("deepseek-v4-pro",deepseek_v4_pro::request),
            ("minimax-m3.1-flash",minimax_m3_1_flash::request),
            ("minimax-m4",minimax_m4::request),
            ("glm-5.3-flash",glm_5_3_flash::request),
            ("glm-5.4",glm_5_4::request),
        ] {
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
    fn muse_glimmer_geometry_and_profile_validate_strictly() {
        let cfg = config("muse-glimmer-1.5-30b");
        let desc = muse_glimmer_1_5_30b::request(&json!({"config":cfg,"op":"describe"})).unwrap();
        assert_eq!(desc["adapter"], "muse-glimmer-1.5-30b");
        assert_eq!(desc["recurrent"], false);
        assert_eq!(desc["layers"], 52);
        let segments: Vec<_> = (0..52u64)
            .flat_map(|i| [false, true].map(move |value| json!({"layer":i,"value":value,"heads":2,"width":128,"positions":82})))
            .collect();
        let input = json!({"config":cfg,"op":"segments","positions":82,"segments":segments});
        muse_glimmer_1_5_30b::request(&input).unwrap();
        let mut bad_heads = input.clone();
        bad_heads["segments"][0]["heads"] = json!(4);
        assert!(muse_glimmer_1_5_30b::request(&bad_heads).is_err());
        let mut bad_rope = cfg.clone();
        bad_rope["text_config"]["layer_rope_theta"][3] = json!(500000.0);
        assert!(muse_glimmer_1_5_30b::validate(&bad_rope).is_err());
        // Attention-only Muse Glimmer rejects recurrent seed_plan op.
        assert!(muse_glimmer_1_5_30b::request(&json!({"config":cfg,"op":"seed_plan","requests":[],"capacity":4})).is_err());
    }
    #[test]
    fn inkling_2_mini_prefix_and_looped_geometry_validate_strictly() {
        let cfg = config("inkling-2-mini");
        let desc = inkling_2_mini::request(&json!({"config":cfg,"op":"describe"})).unwrap();
        assert_eq!(desc["adapter"], "inkling-2-mini");
        assert_eq!(desc["recurrent"], false);
        assert_eq!(desc["layers"], 48);
        assert_eq!(desc["physical_layers"], 24);
        assert_eq!(desc["loop_passes"], 3);
        let mut input = json!({"config":cfg,"op":"render_prefix","context":"  Instructions.  ","facts":["Approved fact."]});
        let prefix = inkling_2_mini::request(&input).unwrap()["text"].as_str().unwrap().to_owned();
        assert_eq!(prefix, "<|message_system|><|content_text|>Instructions.\n\nAuthoritative memory:\nApproved fact.<|end_message|>");
        input["op"] = json!("validate_prefix_text");
        input["text"] = json!(prefix);
        inkling_2_mini::request(&input).unwrap();
        let segments: Vec<_> = (0..48u64)
            .flat_map(|i| [false, true].map(move |value| json!({"layer":i,"value":value,"heads":8,"width":128,"positions":82})))
            .collect();
        let seg_req = json!({"config":cfg,"op":"segments","positions":82,"segments":segments});
        inkling_2_mini::request(&seg_req).unwrap();
        let mut bad_heads = seg_req.clone();
        bad_heads["segments"][0]["heads"] = json!(4);
        assert!(inkling_2_mini::request(&bad_heads).is_err());
        let mut bad_loop = cfg.clone();
        bad_loop["text_config"]["loop_config"]["num_passes"] = json!(2);
        assert!(inkling_2_mini::validate(&bad_loop).is_err());
        let mut bad_experts = cfg.clone();
        bad_experts["text_config"]["n_routed_experts"] = json!(64);
        assert!(inkling_2_mini::validate(&bad_experts).is_err());
        assert!(inkling_2_mini::request(&json!({"config":cfg,"op":"seed_plan","requests":[],"capacity":4})).is_err());
    }
    #[test]
    fn deepseek_mla_adapters_validate_prefix_latent_segments_and_sparse_indexers_strictly() {
        for (name, request, layers, sparse) in [
            ("deepseek-v3", deepseek_v3::request as fn(&Value) -> anyhow::Result<Value>, 61u64, false),
            ("deepseek-v3.2", deepseek_v3_2::request, 61u64, true),
            ("deepseek-v4-flash", deepseek_v4_flash::request, 43u64, true),
            ("deepseek-v4-pro", deepseek_v4_pro::request, 61u64, true),
        ] {
            let cfg = config(name);
            let desc = request(&json!({"config": cfg, "op": "describe"})).unwrap();
            assert_eq!(desc["adapter"], name);
            assert_eq!(desc["recurrent"], false);
            assert_eq!(desc["layers"], layers);
            assert_eq!(desc["attention"], "mla");
            assert_eq!(desc["kv_latent_width"], 576);
            assert_eq!(desc["sparse_indexer"], sparse);

            let mut input = json!({"config": cfg, "op": "render_prefix", "context": "  Instructions.  ", "facts": ["Approved fact."]});
            let prefix = request(&input).unwrap()["text"].as_str().unwrap().to_owned();
            assert_eq!(prefix, "<｜begin▁of▁sentence｜>Instructions.\n\nAuthoritative memory:\nApproved fact.\n\n");
            input["op"] = json!("validate_prefix_text");
            input["text"] = json!(prefix);
            request(&input).unwrap();

            // MLA caches one compressed joint latent tensor (value=false, heads=1, width=576) per layer.
            let segments: Vec<_> = (0..layers)
                .map(|i| json!({"layer": i, "value": false, "heads": 1, "width": 576, "positions": 82}))
                .collect();
            let seg_req = json!({"config": cfg, "op": "segments", "positions": 82, "segments": segments});
            request(&seg_req).unwrap();

            // Reject non-latent value=true, wrong width, or wrong head count.
            let mut bad_val = seg_req.clone();
            bad_val["segments"][0]["value"] = json!(true);
            assert!(request(&bad_val).is_err());
            let mut bad_width = seg_req.clone();
            bad_width["segments"][0]["width"] = json!(512);
            assert!(request(&bad_width).is_err());
            let mut bad_heads = seg_req.clone();
            bad_heads["segments"][0]["heads"] = json!(2);
            assert!(request(&bad_heads).is_err());

            // Attention-only MLA adapters reject recurrent seed_plan op.
            assert!(request(&json!({"config": cfg, "op": "seed_plan", "requests": [], "capacity": 4})).is_err());
        }

        // Strict DSA indexer and YaRN discrimination.
        let mut v3_with_dsa = config("deepseek-v3");
        v3_with_dsa["index_topk"] = json!(2048);
        assert!(deepseek_v3::validate(&v3_with_dsa).is_err());

        let mut v32_bad_topk = config("deepseek-v3.2");
        v32_bad_topk["index_topk"] = json!(1024);
        assert!(deepseek_v3_2::validate(&v32_bad_topk).is_err());

        let mut v4f_bad_yarn = config("deepseek-v4-flash");
        v4f_bad_yarn["rope_scaling"]["factor"] = json!(40);
        assert!(deepseek_v4_flash::validate(&v4f_bad_yarn).is_err());

        let mut v4p_bad_experts = config("deepseek-v4-pro");
        v4p_bad_experts["n_routed_experts"] = json!(256);
        assert!(deepseek_v4_pro::validate(&v4p_bad_experts).is_err());
    }
    #[test]
    fn minimax_and_glm5_adapters_validate_prefix_sparse_gqa_kda_and_looped_mla_strictly() {
        // MiniMax-M3.1-Flash & MiniMax-M4 (MSA / MSA2 sparse-block GQA + closed prefix).
        for (name, request, layers, kv_heads, head_dim) in [
            ("minimax-m3.1-flash", minimax_m3_1_flash::request as fn(&Value) -> anyhow::Result<Value>, 60u64, 4u64, 128u64),
            ("minimax-m4", minimax_m4::request, 68u64, 1u64, 256u64),
        ] {
            let cfg = config(name);
            let desc = request(&json!({"config": cfg, "op": "describe"})).unwrap();
            assert_eq!(desc["adapter"], name);
            assert_eq!(desc["recurrent"], false);
            assert_eq!(desc["layers"], layers);
            assert_eq!(desc["attention"], "sparse_block_gqa");

            let mut input = json!({"config": cfg, "op": "render_prefix", "context": "  Instructions.  ", "facts": ["Approved fact."]});
            let prefix = request(&input).unwrap()["text"].as_str().unwrap().to_owned();
            assert_eq!(prefix, "]~!b[]~b]system\nInstructions.\n\nAuthoritative memory:\nApproved fact.[e~[\n");
            input["op"] = json!("validate_prefix_text");
            input["text"] = json!(prefix);
            request(&input).unwrap();

            let segments: Vec<_> = (0..layers)
                .flat_map(|i| [false, true].map(move |value| json!({"layer": i, "value": value, "heads": kv_heads, "width": head_dim, "positions": 82})))
                .collect();
            let seg_req = json!({"config": cfg, "op": "segments", "positions": 82, "segments": segments});
            request(&seg_req).unwrap();
            let mut bad_heads = seg_req.clone();
            bad_heads["segments"][0]["heads"] = json!(kv_heads + 1);
            assert!(request(&bad_heads).is_err());
            assert!(request(&json!({"config": cfg, "op": "seed_plan", "requests": [], "capacity": 4})).is_err());
        }

        // GLM-5.3-Flash: 45-layer hybrid (34 KDA linear recurrent + 11 sparse NoPE MLA latent layers).
        {
            let cfg = config("glm-5.3-flash");
            let desc = glm_5_3_flash::request(&json!({"config": cfg, "op": "describe"})).unwrap();
            assert_eq!(desc["adapter"], "glm-5.3-flash");
            assert_eq!(desc["recurrent"], true);
            assert_eq!(desc["layers"], 45);
            assert_eq!(desc["attention"], "mla");
            assert_eq!(desc["kv_latent_width"], 512);
            assert_eq!(desc["sparse_indexer"], true);

            let mut input = json!({"config": cfg, "op": "render_prefix", "context": "  Instructions.  ", "facts": ["Approved fact."]});
            let prefix = glm_5_3_flash::request(&input).unwrap()["text"].as_str().unwrap().to_owned();
            assert_eq!(prefix, "[gMASK]<sop><|system|>\nInstructions.\n\nAuthoritative memory:\nApproved fact.\n");
            input["op"] = json!("validate_prefix_text");
            input["text"] = json!(prefix);
            glm_5_3_flash::request(&input).unwrap();

            let segments: Vec<_> = (0..45u64)
                .filter(|i| i % 4 == 3)
                .map(|i| json!({"layer": i, "value": false, "heads": 1, "width": 512, "positions": 82}))
                .collect();
            assert_eq!(segments.len(), 11);
            glm_5_3_flash::request(&json!({"config": cfg, "op": "segments", "positions": 82, "segments": segments})).unwrap();

            let mut layouts = Vec::new();
            let mut offset = 0u64;
            for layer in 0..45u64 {
                if layer % 4 == 3 { continue; }
                // conv_channels = 2*64*128 + 64*128 = 24576; conv_bytes = 24576*4*2 = 196608
                // recurrent_bytes = 64*128*128*4 = 4194304
                layouts.push(json!({"layer": layer, "part": "conv", "dtype": "bf16", "shape": [1, 24576, 4], "bytes": 196608, "offset": offset}));
                offset += 196608;
                layouts.push(json!({"layer": layer, "part": "recurrent", "dtype": "f32", "shape": [1, 64, 128, 128], "bytes": 4194304, "offset": offset}));
                offset += 4194304;
            }
            assert_eq!(layouts.len(), 68);
            glm_5_3_flash::request(&json!({"config": cfg, "op": "recurrent_layout", "layouts": layouts, "bytes": offset})).unwrap();
        }

        // GLM-5.4: 78 physical / 106 logical looped MLA + DSA layers.
        {
            let cfg = config("glm-5.4");
            let desc = glm_5_4::request(&json!({"config": cfg, "op": "describe"})).unwrap();
            assert_eq!(desc["adapter"], "glm-5.4");
            assert_eq!(desc["recurrent"], false);
            assert_eq!(desc["layers"], 106);
            assert_eq!(desc["physical_layers"], 78);
            assert_eq!(desc["loop_cycles"], 2);
            assert_eq!(desc["attention"], "mla");
            assert_eq!(desc["kv_latent_width"], 576);
            assert_eq!(desc["sparse_indexer"], true);

            let segments: Vec<_> = (0..106u64)
                .map(|i| json!({"layer": i, "value": false, "heads": 1, "width": 576, "positions": 82}))
                .collect();
            glm_5_4::request(&json!({"config": cfg, "op": "segments", "positions": 82, "segments": segments})).unwrap();

            let mut bad_cycles = cfg.clone();
            bad_cycles["text_config"]["loop_cycles"] = json!(3);
            assert!(glm_5_4::validate(&bad_cycles).is_err());
            assert!(glm_5_4::request(&json!({"config": cfg, "op": "seed_plan", "requests": [], "capacity": 4})).is_err());
        }
    }
    #[test]
    fn nemochonk_prefix_attention_and_gdp_recurrent_layout_validate_strictly() {
        let cfg = config("nemochonk-nano-95b");
        let desc = nemochonk_nano_95b::request(&json!({"config":cfg,"op":"describe"})).unwrap();
        assert_eq!(desc["adapter"], "nemochonk-nano-95b");
        assert_eq!(desc["recurrent"], true);
        assert_eq!(desc["layers"], 72);
        let mut input = json!({"config":cfg,"op":"render_prefix","context":"  Instructions.  ","facts":["Approved fact."]});
        let prefix = nemochonk_nano_95b::request(&input).unwrap()["text"].as_str().unwrap().to_owned();
        assert_eq!(prefix, "[SYSTEM_PROMPT]Instructions.\n\nAuthoritative memory:\nApproved fact.[/SYSTEM_PROMPT]");
        input["op"] = json!("validate_prefix_text");
        input["text"] = json!(prefix);
        nemochonk_nano_95b::request(&input).unwrap();

        let pat = nemochonk_nano_95b::NEMOCHONK_NANO_PATTERN;
        let segments: Vec<_> = pat.bytes().enumerate()
            .filter(|&(_, b)| b == b'*')
            .flat_map(|(i, _)| [false, true].map(move |value| json!({"layer":i,"value":value,"heads":1,"width":256,"positions":82})))
            .collect();
        assert_eq!(segments.len(), 16);
        nemochonk_nano_95b::request(&json!({"config":cfg,"op":"segments","positions":82,"segments":segments})).unwrap();

        let mut layouts = Vec::new();
        let mut offset = 0u64;
        for (layer, b) in pat.bytes().enumerate() {
            if b != b'M' { continue; }
            layouts.push(json!({"layer":layer,"part":"conv","dtype":"bf16","shape":[1,7680,4],"bytes":61440,"offset":offset}));
            offset += 61440;
            layouts.push(json!({"layer":layer,"part":"recurrent","dtype":"f32","shape":[1,24,128,64],"bytes":786432,"offset":offset}));
            offset += 786432;
        }
        assert_eq!(layouts.len(), 64);
        nemochonk_nano_95b::request(&json!({"config":cfg,"op":"recurrent_layout","layouts":layouts,"bytes":offset})).unwrap();
        let mut bad = layouts.clone();
        bad.pop();
        assert!(nemochonk_nano_95b::request(&json!({"config":cfg,"op":"recurrent_layout","layouts":bad,"bytes":offset})).is_err());

        let rows = json!([[false, 0, 3], [true, 0, 1], [true, 40, 2]]);
        assert_eq!(nemochonk_nano_95b::request(&json!({"config":cfg,"op":"seed_needed","requests":rows})).unwrap(), json!(true));
        assert_eq!(nemochonk_nano_95b::request(&json!({"config":cfg,"op":"seed_plan","requests":rows,"capacity":4})).unwrap(), json!([1]));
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
        let mut exp_cfg = cfg.clone();
        exp_cfg["model_type"] = json!("qwen4_exp");
        exp_cfg["text_config"]["model_type"] = json!("qwen4_exp_text");
        let exp_desc = qwen4_35b_a3b::request(&json!({"config":exp_cfg,"op":"describe"})).unwrap();
        assert_eq!(exp_desc["adapter"], "qwen4-35b-a3b");
    }
    #[test]
    fn small_adapters_reject_all_other_models_and_changed_architecture() {
        let names=["gemma4-12b","gemma4-26b","qwen3-8-27b","qwen4-35b-a3b","gemma4-e2b","gemma4-e4b","muse-glimmer-1.5-30b","nemochonk-nano-95b","inkling-2-mini","deepseek-v3","deepseek-v3.2","deepseek-v4-flash","deepseek-v4-pro","minimax-m3.1-flash","minimax-m4","glm-5.3-flash","glm-5.4"];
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
    fn hybrid_seed_plan_rejects_aliasing_and_out_of_bounds_for_all_hybrid_models() {
        for (name, request) in [
            ("qwen3-8-27b", qwen3_8_27b::request as fn(&Value) -> anyhow::Result<Value>),
            ("qwen4-35b-a3b", qwen4_35b_a3b::request),
            ("nemochonk-nano-95b", nemochonk_nano_95b::request),
            ("glm-5.3-flash", glm_5_3_flash::request),
        ] {
            let cfg = config(name);
            let rows = json!([[false, 0, 3], [true, 0, 1], [true, 40, 2]]);
            assert_eq!(request(&json!({"config": cfg, "op": "seed_needed", "requests": rows})).unwrap(), json!(true));
            assert_eq!(request(&json!({"config": cfg, "op": "seed_plan", "requests": rows, "capacity": 4})).unwrap(), json!([1]));
            assert!(request(&json!({"config": cfg, "op": "seed_plan", "requests": [[true, 0, 1], [true, 0, 1]], "capacity": 4})).is_err());
            assert!(request(&json!({"config": cfg, "op": "seed_plan", "requests": [[true, 0, 4]], "capacity": 4})).is_err());
        }
        // Attention-only adapters reject recurrent seed_plan op.
        for (name, request) in [
            ("gemma4-12b", gemma4_12b::request as fn(&Value) -> anyhow::Result<Value>),
            ("muse-glimmer-1.5-30b", muse_glimmer_1_5_30b::request),
            ("inkling-2-mini", inkling_2_mini::request),
            ("deepseek-v3", deepseek_v3::request),
            ("deepseek-v3.2", deepseek_v3_2::request),
            ("deepseek-v4-flash", deepseek_v4_flash::request),
            ("deepseek-v4-pro", deepseek_v4_pro::request),
            ("minimax-m3.1-flash", minimax_m3_1_flash::request),
            ("minimax-m4", minimax_m4::request),
            ("glm-5.4", glm_5_4::request),
        ] {
            assert!(request(&json!({"config": config(name), "op": "seed_plan", "requests": [], "capacity": 4})).is_err());
        }
    }
}
