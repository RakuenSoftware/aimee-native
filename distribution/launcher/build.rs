//! Code-generates `SUPPORTED_MODELS` and `MODEL_CATALOG` from the single
//! source-of-truth manifest at `distribution/models.json` using only `std`.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

#[derive(Debug)]
enum Json {
    Object(Vec<(String, Json)>),
    Array(Vec<Json>),
    Str(String),
    Bool(bool),
    Num,
    Null,
}

impl Json {
    fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&Json> {
        self.as_object()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) {
        self.skip_ws();
        assert!(
            self.bytes.get(self.pos) == Some(&ch),
            "models.json: expected '{}' at byte {}",
            ch as char,
            self.pos
        );
        self.pos += 1;
    }

    fn parse_str(&mut self) -> String {
        self.expect(b'"');
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return out,
                b'\\' => {
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        other => panic!("models.json: unsupported escape \\{}", other as char),
                    }
                }
                other => out.push(other as char),
            }
        }
        panic!("models.json: unterminated string");
    }

    fn parse_value(&mut self) -> Json {
        match self.peek().expect("models.json: unexpected EOF") {
            b'{' => {
                self.pos += 1;
                let mut entries = Vec::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Json::Object(entries);
                }
                loop {
                    let k = self.parse_str();
                    self.expect(b':');
                    let v = self.parse_value();
                    entries.push((k, v));
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Json::Object(entries);
                        }
                        other => panic!("models.json: expected ',' or '}}', got {other:?}"),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Json::Array(items);
                }
                loop {
                    items.push(self.parse_value());
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Json::Array(items);
                        }
                        other => panic!("models.json: expected ',' or ']', got {other:?}"),
                    }
                }
            }
            b'"' => Json::Str(self.parse_str()),
            b't' => {
                assert!(self.bytes[self.pos..].starts_with(b"true"));
                self.pos += 4;
                Json::Bool(true)
            }
            b'f' => {
                assert!(self.bytes[self.pos..].starts_with(b"false"));
                self.pos += 5;
                Json::Bool(false)
            }
            b'n' => {
                assert!(self.bytes[self.pos..].starts_with(b"null"));
                self.pos += 4;
                Json::Null
            }
            b'-' | b'0'..=b'9' => {
                while self.pos < self.bytes.len()
                    && matches!(self.bytes[self.pos], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    self.pos += 1;
                }
                Json::Num
            }
            other => panic!("models.json: unexpected byte '{}'", other as char),
        }
    }
}

fn dialect_variant(name: &str) -> &'static str {
    match name {
        "qwen_xml" => "crate::native_tools::ModelToolDialect::QwenXml",
        "gemma4" => "crate::native_tools::ModelToolDialect::Gemma4",
        "muse_atem" => "crate::native_tools::ModelToolDialect::MuseAtem",
        "mistral_tekken" => "crate::native_tools::ModelToolDialect::MistralTekken",
        "inkling2" => "crate::native_tools::ModelToolDialect::Inkling2",
        "deepseek_dsml" => "crate::native_tools::ModelToolDialect::DeepSeekDsml",
        "minimax_xml" => "crate::native_tools::ModelToolDialect::MiniMaxXml",
        "glm_xml" => "crate::native_tools::ModelToolDialect::GlmXml",
        "generic_json" => "crate::native_tools::ModelToolDialect::GenericJson",
        other => panic!("models.json: unknown dialect '{other}'"),
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let models_path = manifest_dir.parent().unwrap().join("models.json");
    println!("cargo:rerun-if-changed={}", models_path.display());

    let raw = fs::read_to_string(&models_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", models_path.display()));
    let root = Parser::new(&raw).parse_value();
    let models = root
        .get("models")
        .and_then(Json::as_array)
        .expect("models.json: missing 'models' array");
    assert!(!models.is_empty(), "models.json: 'models' array must be non-empty");

    let mut out = String::new();
    out.push_str("// @generated from distribution/models.json by build.rs\n\n");
    out.push_str("/// Canonical model adapters supported by Aimee Native across all inference engines.\n");
    out.push_str("pub const SUPPORTED_MODELS: &[&str] = &[\n");
    for entry in models {
        let id = entry
            .get("id")
            .and_then(Json::as_str)
            .expect("models.json: model missing string 'id'");
        writeln!(out, "    {id:?},").unwrap();
    }
    out.push_str("];\n\n");

    out.push_str("/// Canonical per-model metadata generated from `distribution/models.json`.\n");
    out.push_str("pub const MODEL_CATALOG: &[ModelCatalogEntry] = &[\n");
    for entry in models {
        let id = entry
            .get("id")
            .and_then(Json::as_str)
            .expect("models.json: model missing string 'id'");
        let dialect = entry
            .get("dialect")
            .and_then(Json::as_str)
            .expect("models.json: model missing string 'dialect'");
        let pin_qsa = entry
            .get("pin_qsa")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let variant = dialect_variant(dialect);
        writeln!(
            out,
            "    ModelCatalogEntry {{ id: {id:?}, dialect: {variant}, pin_qsa: {pin_qsa} }},"
        )
        .unwrap();
    }
    out.push_str("];\n");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    fs::write(out_dir.join("model_catalog.rs"), out).unwrap();
}
