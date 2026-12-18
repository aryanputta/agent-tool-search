//! Minimal JSONL reader/writer for tool corpora and labeled queries.
//! Intentionally tiny — no serde — so the crate stays `std`-only.

use crate::schema::{Tool, ToolParam};
use crate::session::{TrajTurn, Trajectory};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct LabeledJsonQuery {
    pub text: String,
    pub relevant: Vec<String>,
}

pub fn load_tools_jsonl(path: &Path) -> Result<Vec<Tool>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut tools = Vec::new();
    for (i, line) in BufReader::new(f).lines().enumerate() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let obj = parse_object(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        tools.push(tool_from_obj(tools.len() as u32, &obj));
    }
    Ok(tools)
}

fn tool_from_obj(id: u32, obj: &[(String, Json)]) -> Tool {
    let external_id = obj_str(obj, "id").unwrap_or_default();
    let mut namespace = obj_str(obj, "namespace").unwrap_or_default();
    let mut name = obj_str(obj, "name").unwrap_or_default();
    if name.is_empty() {
        name = external_id.clone();
    }
    if namespace.is_empty() {
        if let Some((ns, rest)) = name.split_once('.') {
            if !rest.is_empty() {
                namespace = ns.to_string();
                name = rest.to_string();
            }
        }
    }
    if namespace.is_empty() {
        namespace = "tool".into();
    }
    let description = obj_str(obj, "description").unwrap_or_else(|| {
        obj_str(obj, "documentation")
            .or_else(|| obj_str(obj, "doc"))
            .unwrap_or_default()
    });
    let tags = obj_str_list(obj, "tags");
    let params = obj_params(obj);
    let mut t = Tool {
        id,
        namespace,
        name,
        description,
        params,
        tags,
        schema_tokens: 0,
        key: if external_id.is_empty() {
            String::new()
        } else {
            external_id
        },
    };
    if t.name.is_empty() {
        t.name = format!("tool_{id}");
    }
    t.finalize_tokens();
    if t.key.is_empty() {
        t.key = t.qualified_name();
    }
    t
}

/// Load a catalog from JSONL **or** a JSON array of tool objects.
pub fn load_tools_path(path: &Path) -> Result<Vec<Tool>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let t = text.trim();
    if t.starts_with('[') {
        match parse_json(t)? {
            Json::Arr(xs) => {
                let mut tools = Vec::new();
                for x in xs {
                    if let Json::Obj(obj) = x {
                        tools.push(tool_from_obj(tools.len() as u32, &obj));
                    }
                }
                Ok(tools)
            }
            _ => Err("expected JSON array of tools".into()),
        }
    } else {
        load_tools_jsonl(path)
    }
}

pub fn load_queries_jsonl(path: &Path) -> Result<Vec<LabeledJsonQuery>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut qs = Vec::new();
    for (i, line) in BufReader::new(f).lines().enumerate() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let obj = parse_object(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        let text = obj_str(&obj, "query")
            .or_else(|| obj_str(&obj, "text"))
            .unwrap_or_default();
        if text.is_empty() {
            continue;
        }
        let mut relevant = obj_str_list(&obj, "relevant");
        if relevant.is_empty() {
            relevant = obj_str_list(&obj, "relevant_ids");
        }
        if relevant.is_empty() {
            if let Some(s) = obj_str(&obj, "relevant") {
                relevant = vec![s];
            }
        }
        qs.push(LabeledJsonQuery { text, relevant });
    }
    Ok(qs)
}

pub fn load_trajectories_jsonl(path: &Path) -> Result<Vec<Trajectory>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in BufReader::new(f).lines().enumerate() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let obj = parse_object(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        let id = obj_str(&obj, "id").unwrap_or_else(|| format!("traj-{i}"));
        let mut turns = Vec::new();
        if let Some((_, Json::Arr(xs))) = obj.iter().find(|(k, _)| k == "turns") {
            for t in xs {
                let Json::Obj(o) = t else {
                    continue;
                };
                let query = obj_str(o, "query")
                    .or_else(|| obj_str(o, "text"))
                    .or_else(|| obj_str(o, "user"))
                    .unwrap_or_default();
                if query.is_empty() {
                    continue;
                }
                let relevant = obj_str_list(o, "relevant");
                turns.push(TrajTurn { query, relevant });
            }
        }
        if turns.is_empty() {
            continue;
        }
        out.push(Trajectory { id, turns });
    }
    Ok(out)
}

pub fn write_tools_jsonl(path: &Path, tools: &[Tool]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    for t in tools {
        let mut params = String::from("[");
        for (i, p) in t.params.iter().enumerate() {
            if i > 0 {
                params.push(',');
            }
            params.push_str(&format!(
                "{{\"name\":{},\"type\":{},\"description\":{},\"required\":{}}}",
                json_escape(&p.name),
                json_escape(&p.ty),
                json_escape(&p.description),
                p.required
            ));
        }
        params.push(']');
        let mut tags = String::from("[");
        for (i, tag) in t.tags.iter().enumerate() {
            if i > 0 {
                tags.push(',');
            }
            tags.push_str(&json_escape(tag));
        }
        tags.push(']');
        writeln!(
            f,
            "{{\"id\":{},\"namespace\":{},\"name\":{},\"description\":{},\"tags\":{tags},\"params\":{params}}}",
            json_escape(&t.qualified_name()),
            json_escape(&t.namespace),
            json_escape(&t.name),
            json_escape(&t.description),
        )
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(())
}

pub fn write_queries_jsonl(path: &Path, qs: &[LabeledJsonQuery]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    for q in qs {
        let mut rel = String::from("[");
        for (i, r) in q.relevant.iter().enumerate() {
            if i > 0 {
                rel.push(',');
            }
            rel.push_str(&json_escape(r));
        }
        rel.push(']');
        writeln!(
            f,
            "{{\"query\":{},\"relevant\":{rel}}}",
            json_escape(&q.text)
        )
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

pub fn obj_str(obj: &[(String, Json)], key: &str) -> Option<String> {
    obj.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
        Json::Str(s) => Some(s.clone()),
        Json::Num(n) => Some(n.to_string()),
        _ => None,
    })
}

pub fn obj_str_list(obj: &[(String, Json)], key: &str) -> Vec<String> {
    let Some((_, v)) = obj.iter().find(|(k, _)| k == key) else {
        return Vec::new();
    };
    match v {
        Json::Arr(xs) => xs
            .iter()
            .filter_map(|x| match x {
                Json::Str(s) => Some(s.clone()),
                Json::Obj(o) => obj_str(o, "id").or_else(|| obj_str(o, "name")),
                _ => None,
            })
            .collect(),
        Json::Str(s) => {
            let t = s.trim();
            if t.starts_with('[') {
                if let Ok(Json::Arr(xs)) = parse_json(t) {
                    return xs
                        .iter()
                        .filter_map(|x| match x {
                            Json::Str(s) => Some(s.clone()),
                            Json::Obj(o) => obj_str(o, "id"),
                            _ => None,
                        })
                        .collect();
                }
            }
            vec![s.clone()]
        }
        _ => Vec::new(),
    }
}

fn obj_params(obj: &[(String, Json)]) -> Vec<ToolParam> {
    let v = obj
        .iter()
        .find(|(k, _)| k == "params" || k == "parameters")
        .map(|(_, v)| v);
    let Some(v) = v else {
        return Vec::new();
    };
    match v {
        Json::Arr(xs) => xs
            .iter()
            .filter_map(|x| match x {
                Json::Obj(o) => Some(ToolParam {
                    name: obj_str(o, "name").unwrap_or_default(),
                    ty: obj_str(o, "type")
                        .or_else(|| obj_str(o, "ty"))
                        .unwrap_or_else(|| "string".into()),
                    description: obj_str(o, "description").unwrap_or_default(),
                    required: matches!(
                        o.iter().find(|(k, _)| k == "required").map(|(_, v)| v),
                        Some(Json::Bool(true))
                    ),
                }),
                Json::Str(s) => Some(ToolParam {
                    name: s.clone(),
                    ty: "string".into(),
                    description: String::new(),
                    required: false,
                }),
                _ => None,
            })
            .collect(),
        Json::Obj(props) => {
            // OpenAPI-ish { "properties": { "foo": { "type": "...", "description": "..." } } }
            let inner = props
                .iter()
                .find(|(k, _)| k == "properties")
                .and_then(|(_, v)| match v {
                    Json::Obj(o) => Some(o.as_slice()),
                    _ => None,
                })
                .unwrap_or(props.as_slice());
            inner
                .iter()
                .map(|(k, v)| {
                    let (ty, desc) = match v {
                        Json::Obj(o) => (
                            obj_str(o, "type").unwrap_or_else(|| "string".into()),
                            obj_str(o, "description").unwrap_or_default(),
                        ),
                        Json::Str(s) => ("string".into(), s.clone()),
                        _ => ("string".into(), String::new()),
                    };
                    ToolParam {
                        name: k.clone(),
                        ty,
                        description: desc,
                        required: false,
                    }
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

fn parse_object(s: &str) -> Result<Vec<(String, Json)>, String> {
    match parse_json(s)? {
        Json::Obj(o) => Ok(o),
        _ => Err("expected JSON object".into()),
    }
}

pub fn parse_json(s: &str) -> Result<Json, String> {
    let mut p = Parser {
        b: s.as_bytes(),
        i: 0,
    };
    let v = p.parse_val()?;
    p.skip_ws();
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn parse_val(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => Ok(Json::Str(self.parse_str()?)),
            Some(b't') => {
                self.eat_lit(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.eat_lit(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.eat_lit(b"null")?;
                Ok(Json::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_num(),
            _ => Err("invalid JSON value".into()),
        }
    }
    fn eat_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b.get(self.i..self.i + lit.len()) != Some(lit) {
            return Err("invalid literal".into());
        }
        self.i += lit.len();
        Ok(())
    }
    fn parse_obj(&mut self) -> Result<Json, String> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.i += 1;
                break;
            }
            if !out.is_empty() {
                if self.peek() != Some(b',') {
                    return Err("expected comma in object".into());
                }
                self.i += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    break;
                }
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected colon".into());
            }
            self.i += 1;
            let v = self.parse_val()?;
            out.push((k, v));
        }
        Ok(Json::Obj(out))
    }
    fn parse_arr(&mut self) -> Result<Json, String> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.i += 1;
                break;
            }
            if !out.is_empty() {
                if self.peek() != Some(b',') {
                    return Err("expected comma in array".into());
                }
                self.i += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    break;
                }
            }
            out.push(self.parse_val()?);
        }
        Ok(Json::Arr(out))
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.peek() != Some(b'"') {
            return Err("expected string".into());
        }
        self.i += 1;
        let mut s = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            match c {
                b'"' => return Ok(s),
                b'\\' => {
                    let e = self.b.get(self.i).copied().ok_or("truncated escape")?;
                    self.i += 1;
                    match e {
                        b'"' | b'\\' | b'/' => s.push(e as char),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            if self.i + 4 > self.b.len() {
                                return Err("bad unicode escape".into());
                            }
                            let hex = std::str::from_utf8(&self.b[self.i..self.i + 4])
                                .map_err(|_| "bad unicode escape")?;
                            let cp = u32::from_str_radix(hex, 16).map_err(|_| "bad unicode")?;
                            if let Some(ch) = char::from_u32(cp) {
                                s.push(ch);
                            }
                            self.i += 4;
                        }
                        _ => s.push(e as char),
                    }
                }
                c => s.push(c as char),
            }
        }
        Err("unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<Json, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while self.peek().map(|c| c.is_ascii_digit()).unwrap_or(false) {
            self.i += 1;
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            while self.peek().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap_or("0");
        let n = s.parse::<f64>().unwrap_or(0.0);
        Ok(Json::Num(n))
    }
}

impl Json {
    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(o) => Some(o),
            _ => None,
        }
    }
    pub fn get(&self, k: &str) -> Option<&Json> {
        self.as_object()?
            .iter()
            .find(|(x, _)| x == k)
            .map(|(_, v)| v)
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            Json::Str(s) => s.parse().ok(),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        self.as_f64().map(|n| n as u64)
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tool_line() {
        let o = parse_object(
            r#"{"id":"stripe.create_refund","namespace":"stripe","name":"create_refund","description":"Refund","tags":["payments"],"params":[{"name":"charge_id","type":"string"}]}"#,
        )
        .unwrap();
        assert_eq!(obj_str(&o, "namespace").unwrap(), "stripe");
        assert_eq!(obj_str_list(&o, "tags"), vec!["payments"]);
    }
}
