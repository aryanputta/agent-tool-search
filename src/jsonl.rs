//! Minimal JSON reader/writer for tool corpora and labeled queries.
//! Intentionally tiny — no serde — so the crate stays `std`-only.
//!
//! [`load_tools_path`] accepts a `.json` / `.jsonl` file or a directory and
//! auto-detects MCP `tools/list`, Anthropic tool arrays, OpenAI function
//! definitions, OpenAPI 3 / Swagger, and generic JSON documents.

use crate::schema::{Tool, ToolParam};
use crate::session::{TrajTurn, Trajectory};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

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
    tool_from_def(obj, id, "")
}

/// Load tools from a JSON/JSONL file or a directory of them.
///
/// Directory walks are recursive, skip hidden directories plus `node_modules`
/// and `target`, and visit `.json` / `.jsonl` files in sorted path order.
/// Tool ids are `0..n` in that order.
///
/// Recognized documents: MCP `tools/list` (and JSON-RPC `result.tools`),
/// Anthropic `input_schema` / `inputSchema`, OpenAI `type: function`,
/// OpenAPI 3 / Swagger `paths`, JSON arrays of those, and generic JSON
/// objects or records.
pub fn load_tools_path(path: &Path) -> Result<Vec<Tool>, String> {
    let meta = fs::metadata(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut tools = if meta.is_dir() {
        let mut files = Vec::new();
        collect_json_files(path, &mut files)?;
        files.sort();
        let mut tools = Vec::new();
        for f in &files {
            tools.extend(load_tools_file(f, path)?);
        }
        tools
    } else {
        load_tools_file(path, path.parent().unwrap_or(path))?
    };
    for (i, t) in tools.iter_mut().enumerate() {
        t.id = i as u32;
    }
    Ok(tools)
}

fn collect_json_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries = Vec::new();
    for ent in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
        entries.push(ent.map_err(|e| format!("read {}: {e}", dir.display()))?);
    }
    entries.sort_by_key(|e| e.file_name());
    for ent in entries {
        let name = ent.file_name();
        let name = name.to_string_lossy();
        let ft = ent
            .file_type()
            .map_err(|e| format!("stat {}: {e}", ent.path().display()))?;
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            if name.starts_with('.') || name == "node_modules" || name == "target" {
                continue;
            }
            collect_json_files(&ent.path(), out)?;
            continue;
        }
        if !ft.is_file() || name.starts_with('.') {
            continue;
        }
        let ext = ent
            .path()
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "json" || ext == "jsonl" {
            out.push(ent.path());
        }
    }
    Ok(())
}

fn namespace_hint(path: &Path, root: &Path) -> String {
    if let Some(parent) = path.parent() {
        if parent != root {
            if let Some(name) = parent.file_name().and_then(|s| s.to_str()) {
                if !name.is_empty() && name != "." {
                    return name.to_string();
                }
            }
        }
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("doc")
        .to_string()
}

fn load_tools_file(path: &Path, root: &Path) -> Result<Vec<Tool>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let text = raw.trim_start_matches('\u{feff}').trim();
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let hint = namespace_hint(path, root);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "jsonl" {
        return load_tools_text_jsonl(text, path, &hint);
    }
    match parse_document(text) {
        Ok(v) => Ok(tools_from_value(v, &hint)),
        Err(e) => {
            let lines = text.lines().filter(|l| !l.trim().is_empty()).count();
            if lines > 1 {
                load_tools_text_jsonl(text, path, &hint)
            } else {
                Err(format!("{}: {e}", path.display()))
            }
        }
    }
}

fn load_tools_text_jsonl(text: &str, path: &Path, hint: &str) -> Result<Vec<Tool>, String> {
    let mut tools = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v = parse_json(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        tools.extend(tools_from_value(v, hint));
    }
    Ok(tools)
}

fn tools_from_value(v: Json, hint: &str) -> Vec<Tool> {
    match v {
        Json::Obj(o) => tools_from_object(o, hint),
        Json::Arr(xs) => tools_from_array(xs, hint),
        other => vec![generic_tool(&[("value".into(), other)], hint, 0)],
    }
}

fn tools_from_object(o: Vec<(String, Json)>, hint: &str) -> Vec<Tool> {
    if is_openapi(&o) {
        return tools_from_openapi(&o, hint);
    }
    if let Some(arr) = mcp_tools_array(&o) {
        return tools_from_array(arr, hint);
    }
    if is_tool_def(&o) {
        return vec![tool_from_def(&o, 0, hint)];
    }
    vec![generic_tool(&o, hint, 0)]
}

fn tools_from_array(xs: Vec<Json>, hint: &str) -> Vec<Tool> {
    let mut out = Vec::new();
    for (i, v) in xs.into_iter().enumerate() {
        match v {
            Json::Obj(o) if is_openapi(&o) => out.extend(tools_from_openapi(&o, hint)),
            Json::Obj(o) if is_tool_def(&o) => out.push(tool_from_def(&o, i as u32, hint)),
            Json::Obj(o) => out.push(generic_tool(&o, hint, i)),
            other => out.push(generic_tool(&[("value".into(), other)], hint, i)),
        }
    }
    out
}

fn mcp_tools_array(o: &[(String, Json)]) -> Option<Vec<Json>> {
    if let Some(arr) = obj_obj_array(o, "tools") {
        return Some(arr);
    }
    if let Some(Json::Obj(result)) = obj_get(o, "result") {
        if let Some(arr) = obj_obj_array(result, "tools") {
            return Some(arr);
        }
    }
    None
}

fn obj_obj_array(o: &[(String, Json)], key: &str) -> Option<Vec<Json>> {
    match obj_get(o, key) {
        Some(Json::Arr(xs)) if xs.iter().all(|v| matches!(v, Json::Obj(_))) => Some(xs.clone()),
        _ => None,
    }
}

fn is_openapi(o: &[(String, Json)]) -> bool {
    let has_ver = obj_str(o, "openapi").is_some() || obj_str(o, "swagger").is_some();
    has_ver && matches!(obj_get(o, "paths"), Some(Json::Obj(_)))
}

const HTTP_METHODS: &[&str] = &[
    "get", "put", "post", "delete", "options", "head", "patch", "trace",
];

fn tools_from_openapi(o: &[(String, Json)], hint: &str) -> Vec<Tool> {
    let Some(Json::Obj(paths)) = obj_get(o, "paths") else {
        return Vec::new();
    };
    let mut tools = Vec::new();
    for (path, item) in paths {
        let Json::Obj(item) = item else {
            continue;
        };
        for method in HTTP_METHODS {
            let Some(Json::Obj(op)) = obj_get(item, method) else {
                continue;
            };
            let name = obj_str(op, "operationId")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| method_path_name(method, path));
            let tags = obj_str_list(op, "tags");
            let namespace = tags
                .first()
                .cloned()
                .filter(|s| !s.is_empty())
                .or_else(|| path_namespace(path))
                .unwrap_or_else(|| {
                    if hint.is_empty() {
                        "api".into()
                    } else {
                        hint.to_string()
                    }
                });
            let summary = obj_str(op, "summary");
            let desc = obj_str(op, "description");
            let mut description = match (summary, desc) {
                (Some(s), Some(d)) if s != d => format!("{s}\n{d}"),
                (Some(s), _) => s,
                (_, Some(d)) => d,
                _ => String::new(),
            };
            if !description.is_empty() {
                description.push('\n');
            }
            description.push_str(method);
            description.push(' ');
            description.push_str(path);
            let mut params = Vec::new();
            if let Some(p) = obj_get(item, "parameters") {
                collect_openapi_params(&mut params, p);
            }
            if let Some(p) = obj_get(op, "parameters") {
                collect_openapi_params(&mut params, p);
            }
            if let Some(body) = obj_get(op, "requestBody") {
                if let Some(schema) = request_body_schema(body) {
                    push_unique_params(&mut params, params_of_schema(schema));
                }
            }
            tools.push(finish_tool(Tool {
                id: tools.len() as u32,
                namespace,
                name,
                description,
                params,
                tags,
                schema_tokens: 0,
                key: String::new(),
            }));
        }
    }
    tools
}

fn method_path_name(method: &str, path: &str) -> String {
    let mut s = method.to_ascii_lowercase();
    for c in path.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    while s.ends_with('_') {
        s.pop();
    }
    if s.is_empty() {
        "operation".into()
    } else {
        s
    }
}

fn path_namespace(path: &str) -> Option<String> {
    for seg in path.split('/') {
        let seg = seg.trim();
        if seg.is_empty() || seg.starts_with('{') {
            continue;
        }
        return Some(seg.to_string());
    }
    None
}

fn collect_openapi_params(dst: &mut Vec<ToolParam>, v: &Json) {
    let Json::Arr(xs) = v else {
        return;
    };
    for x in xs {
        let Json::Obj(o) = x else {
            continue;
        };
        if obj_str(o, "in").as_deref() == Some("body") {
            if let Some(schema) = obj_get(o, "schema") {
                push_unique_params(dst, params_of_schema(schema));
                continue;
            }
        }
        if let Some(p) = param_from_obj(o) {
            push_unique_params(dst, vec![p]);
        }
    }
}

fn request_body_schema(body: &Json) -> Option<&Json> {
    let Json::Obj(o) = body else {
        return None;
    };
    if obj_get(o, "schema").is_some() {
        return obj_get(o, "schema");
    }
    let Json::Obj(content) = obj_get(o, "content")? else {
        return None;
    };
    if let Some(Json::Obj(media)) = obj_get(content, "application/json") {
        if obj_get(media, "schema").is_some() {
            return obj_get(media, "schema");
        }
    }
    for (_, media) in content {
        if let Json::Obj(media) = media {
            if obj_get(media, "schema").is_some() {
                return obj_get(media, "schema");
            }
        }
    }
    None
}

fn params_of_schema(schema: &Json) -> Vec<ToolParam> {
    let wrapper = [("input_schema".into(), schema.clone())];
    obj_params(&wrapper)
}

fn push_unique_params(dst: &mut Vec<ToolParam>, extra: Vec<ToolParam>) {
    for p in extra {
        if p.name.is_empty() || dst.iter().any(|e| e.name == p.name) {
            continue;
        }
        dst.push(p);
    }
}

fn is_tool_def(o: &[(String, Json)]) -> bool {
    let o = unwrap_function(o);
    let has_name = obj_str(o, "name").is_some_and(|s| !s.is_empty());
    if !has_name {
        return false;
    }
    obj_get(o, "description").is_some()
        || obj_get(o, "input_schema").is_some()
        || obj_get(o, "inputSchema").is_some()
        || obj_get(o, "parameters").is_some()
        || obj_get(o, "params").is_some()
        || obj_get(o, "documentation").is_some()
        || obj_get(o, "doc").is_some()
}

fn unwrap_function(o: &[(String, Json)]) -> &[(String, Json)] {
    if let Some(Json::Obj(f)) = obj_get(o, "function") {
        let typed = obj_str(o, "type").is_some_and(|t| t.eq_ignore_ascii_case("function"));
        if typed || obj_str(f, "name").is_some() {
            return f;
        }
    }
    o
}

fn tool_from_def(obj: &[(String, Json)], id: u32, ns_hint: &str) -> Tool {
    let obj = unwrap_function(obj);
    let external_id = obj_str(obj, "id").unwrap_or_default();
    let mut namespace = obj_str(obj, "namespace").unwrap_or_default();
    let mut name = obj_str(obj, "name").unwrap_or_default();
    if name.is_empty() {
        name = external_id.clone();
    }
    if namespace.is_empty() {
        if let Some((ns, rest)) = name.split_once('.') {
            if !ns.is_empty() && !rest.is_empty() {
                namespace = ns.to_string();
                name = rest.to_string();
            }
        }
    }
    if namespace.is_empty() {
        namespace = if ns_hint.is_empty() {
            "tool".into()
        } else {
            ns_hint.to_string()
        };
    }
    let description = obj_str(obj, "description")
        .or_else(|| obj_str(obj, "documentation"))
        .or_else(|| obj_str(obj, "doc"))
        .or_else(|| obj_str(obj, "summary"))
        .unwrap_or_default();
    finish_tool(Tool {
        id,
        namespace,
        name,
        description,
        params: obj_params(obj),
        tags: obj_str_list(obj, "tags"),
        schema_tokens: 0,
        key: external_id,
    })
}

fn generic_tool(obj: &[(String, Json)], ns_hint: &str, index: usize) -> Tool {
    let external_id = obj_str(obj, "id").unwrap_or_default();
    let name = ["id", "name", "title", "key", "slug", "operationId"]
        .iter()
        .find_map(|k| obj_str(obj, k).filter(|s| !s.is_empty()))
        .unwrap_or_else(|| format!("item_{index}"));
    let namespace = obj_str(obj, "namespace")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if ns_hint.is_empty() {
                "doc".into()
            } else {
                ns_hint.to_string()
            }
        });
    let (description, params) = flatten_record(obj);
    finish_tool(Tool {
        id: index as u32,
        namespace,
        name,
        description,
        params,
        tags: obj_str_list(obj, "tags"),
        schema_tokens: 0,
        key: external_id,
    })
}

fn flatten_record(obj: &[(String, Json)]) -> (String, Vec<ToolParam>) {
    let mut description = String::new();
    let mut params = Vec::new();
    for (k, v) in obj {
        let preview = val_preview(v, 0);
        if !preview.is_empty() {
            if !description.is_empty() && description.len() < DESC_CAP {
                description.push('\n');
            }
            push_capped(&mut description, k);
            push_capped(&mut description, ": ");
            push_capped(&mut description, &preview);
        }
        if matches!(k.as_str(), "id" | "namespace") {
            continue;
        }
        let ty = match v {
            Json::Str(_) => "string",
            Json::Num(_) => "number",
            Json::Bool(_) => "boolean",
            Json::Arr(_) => "array",
            Json::Obj(_) => "object",
            Json::Null => continue,
        };
        params.push(ToolParam {
            name: k.clone(),
            ty: ty.into(),
            description: clip(&preview, 500),
            required: false,
        });
    }
    (description, params)
}

const DESC_CAP: usize = 8000;

fn push_capped(dst: &mut String, s: &str) {
    if dst.len() >= DESC_CAP {
        return;
    }
    let room = DESC_CAP - dst.len();
    if s.len() <= room {
        dst.push_str(s);
        return;
    }
    let mut end = room;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    dst.push_str(&s[..end]);
}

fn clip(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn val_preview(v: &Json, depth: usize) -> String {
    if depth > 4 {
        return String::new();
    }
    match v {
        Json::Null => String::new(),
        Json::Bool(b) => b.to_string(),
        Json::Num(n) => {
            if n.fract() == 0.0 && n.abs() < 1e15 {
                let i = *n as i64;
                format!("{i}")
            } else {
                format!("{n}")
            }
        }
        Json::Str(s) => s.clone(),
        Json::Arr(xs) => {
            let mut s = String::from("[");
            for (i, x) in xs.iter().take(12).enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&val_preview(x, depth + 1));
                if s.len() > 500 {
                    break;
                }
            }
            s.push(']');
            clip(&s, 500)
        }
        Json::Obj(o) => {
            let mut s = String::from("{");
            for (i, (k, x)) in o.iter().take(12).enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(k);
                s.push('=');
                s.push_str(&val_preview(x, depth + 1));
                if s.len() > 500 {
                    break;
                }
            }
            s.push('}');
            clip(&s, 500)
        }
    }
}

fn finish_tool(mut t: Tool) -> Tool {
    if t.name.is_empty() {
        t.name = format!("tool_{}", t.id);
    }
    if t.namespace.is_empty() {
        t.namespace = "tool".into();
    }
    t.finalize_tokens();
    if t.key.is_empty() {
        t.key = t.qualified_name();
    }
    t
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

fn obj_get<'a>(obj: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    obj.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn obj_params(obj: &[(String, Json)]) -> Vec<ToolParam> {
    const KEYS: &[&str] = &["params", "parameters", "input_schema", "inputSchema"];
    let Some(v) = KEYS.iter().find_map(|k| obj_get(obj, k)) else {
        return Vec::new();
    };
    match v {
        Json::Arr(xs) => xs.iter().filter_map(param_from_val).collect(),
        Json::Obj(props) => params_from_schema_obj(props),
        _ => Vec::new(),
    }
}

fn param_from_val(v: &Json) -> Option<ToolParam> {
    match v {
        Json::Obj(o) => param_from_obj(o),
        Json::Str(s) => Some(ToolParam {
            name: s.clone(),
            ty: "string".into(),
            description: String::new(),
            required: false,
        }),
        _ => None,
    }
}

fn param_from_obj(o: &[(String, Json)]) -> Option<ToolParam> {
    let name = obj_str(o, "name").unwrap_or_default();
    if name.is_empty() {
        return None;
    }
    Some(ToolParam {
        name,
        ty: param_type(o),
        description: obj_str(o, "description").unwrap_or_default(),
        required: matches!(obj_get(o, "required"), Some(Json::Bool(true))),
    })
}

fn param_type(o: &[(String, Json)]) -> String {
    if let Some(t) = obj_str(o, "type").or_else(|| obj_str(o, "ty")) {
        return t;
    }
    if let Some(Json::Obj(schema)) = obj_get(o, "schema") {
        if let Some(t) = obj_str(schema, "type") {
            return t;
        }
    }
    "string".into()
}

fn params_from_schema_obj(props: &[(String, Json)]) -> Vec<ToolParam> {
    let required = obj_str_list(props, "required");
    if let Some(Json::Obj(inner)) = obj_get(props, "properties") {
        return schema_props(inner, &required);
    }
    let meta = props.iter().any(|(k, _)| {
        matches!(
            k.as_str(),
            "type" | "required" | "$schema" | "description" | "additionalProperties" | "$ref"
        )
    });
    if meta {
        return Vec::new();
    }
    schema_props(props, &required)
}

fn schema_props(props: &[(String, Json)], required: &[String]) -> Vec<ToolParam> {
    props
        .iter()
        .filter(|(k, _)| {
            !matches!(
                k.as_str(),
                "type" | "required" | "$schema" | "description" | "additionalProperties" | "$ref"
            )
        })
        .map(|(k, v)| {
            let (ty, desc, req_flag) = match v {
                Json::Obj(o) => (
                    obj_str(o, "type").unwrap_or_else(|| "string".into()),
                    obj_str(o, "description").unwrap_or_default(),
                    matches!(obj_get(o, "required"), Some(Json::Bool(true))),
                ),
                Json::Str(s) => ("string".into(), s.clone(), false),
                _ => ("string".into(), String::new(), false),
            };
            ToolParam {
                name: k.clone(),
                ty,
                description: desc,
                required: req_flag || required.iter().any(|r| r == k),
            }
        })
        .collect()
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

fn parse_document(s: &str) -> Result<Json, String> {
    let mut p = Parser {
        b: s.as_bytes(),
        i: 0,
    };
    let v = p.parse_val()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err("trailing data after JSON value".into());
    }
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
        // Bytes, not `as char`: a raw UTF-8 continuation byte is not a scalar.
        let mut buf = Vec::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            match c {
                b'"' => return Ok(String::from_utf8_lossy(&buf).into_owned()),
                b'\\' => {
                    let e = self.b.get(self.i).copied().ok_or("truncated escape")?;
                    self.i += 1;
                    match e {
                        b'"' | b'\\' | b'/' => buf.push(e),
                        b'b' => buf.push(0x08),
                        b'f' => buf.push(0x0c),
                        b'n' => buf.push(b'\n'),
                        b'r' => buf.push(b'\r'),
                        b't' => buf.push(b'\t'),
                        b'u' => {
                            let cp = self.read_u_escape()?;
                            let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                            let mut tmp = [0u8; 4];
                            buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                        }
                        _ => buf.push(e),
                    }
                }
                c => buf.push(c),
            }
        }
        Err("unterminated string".into())
    }
    fn read_u_escape(&mut self) -> Result<u32, String> {
        let cp = self.read_hex4()?;
        if !(0xD800..=0xDBFF).contains(&cp) {
            return Ok(cp);
        }
        let save = self.i;
        if self.peek() != Some(b'\\') {
            return Ok(cp);
        }
        self.i += 1;
        if self.peek() != Some(b'u') {
            self.i = save;
            return Ok(cp);
        }
        self.i += 1;
        let low = self.read_hex4()?;
        if (0xDC00..=0xDFFF).contains(&low) {
            Ok(0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00)))
        } else {
            self.i = save;
            Ok(cp)
        }
    }
    fn read_hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() {
            return Err("bad unicode escape".into());
        }
        let hex =
            std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "bad unicode escape")?;
        let cp = u32::from_str_radix(hex, 16).map_err(|_| "bad unicode")?;
        self.i += 4;
        Ok(cp)
    }
    fn parse_num(&mut self) -> Result<Json, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            let save = self.i;
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            let exp = self.i;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.i += 1;
            }
            if self.i == exp {
                self.i = save;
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
    use std::path::PathBuf;

    fn write(dir: &Path, rel: &str, body: &str) {
        let p = dir.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, body).unwrap();
    }

    fn temp_dir(label: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "ats-catalog-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn parse_tool_line() {
        let o = parse_object(
            r#"{"id":"stripe.create_refund","namespace":"stripe","name":"create_refund","description":"Refund","tags":["payments"],"params":[{"name":"charge_id","type":"string"}]}"#,
        )
        .unwrap();
        assert_eq!(obj_str(&o, "namespace").unwrap(), "stripe");
        assert_eq!(obj_str_list(&o, "tags"), vec!["payments"]);
    }

    #[test]
    fn scientific_notation_and_utf8_strings() {
        let v = parse_document(r#"[1e-5, 2.5E+10, "café \b\f \u00e9"]"#).unwrap();
        let Json::Arr(xs) = v else { panic!("array") };
        match &xs[0] {
            Json::Num(n) => assert!((n - 1e-5).abs() < 1e-12),
            _ => panic!("num"),
        }
        match &xs[1] {
            Json::Num(n) => assert!((n - 2.5e10).abs() < 1.0),
            _ => panic!("num"),
        }
        match &xs[2] {
            Json::Str(s) => {
                assert!(s.starts_with("café "), "{s}");
                assert!(s.contains('\u{0008}'));
                assert!(s.contains('\u{000c}'));
                assert!(s.contains('é'));
            }
            _ => panic!("str"),
        }
    }

    #[test]
    fn detects_mcp_anthropic_openai_openapi_and_generic() {
        let dir = temp_dir("mix");
        write(
            &dir,
            "mcp/tools.json",
            r#"{"tools":[{"name":"create_refund","description":"Refund a card charge","inputSchema":{"type":"object","required":["charge_id"],"properties":{"charge_id":{"type":"string","description":"Charge"},"amount":{"type":"number"}}}}]}"#,
        );
        write(
            &dir,
            "rpc/wrapped.json",
            r#"{"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"list_charges","description":"List card charges","inputSchema":{"type":"object","properties":{}}}]}}"#,
        );
        write(
            &dir,
            "anthropic/tools.json",
            r#"[{"name":"create_payout","description":"Send a vendor payout","input_schema":{"type":"object","properties":{"vendor_id":{"type":"string","description":"Vendor"}},"required":["vendor_id"]}}]"#,
        );
        write(
            &dir,
            "openai/fns.json",
            r#"[{"type":"function","function":{"name":"freeze_card","description":"Freeze a suspicious card","parameters":{"type":"object","properties":{"card_id":{"type":"string","description":"Card"}},"required":["card_id"]}}}]"#,
        );
        write(
            &dir,
            "openapi/spec.json",
            r#"{"openapi":"3.0.3","paths":{"/v1/refunds":{"post":{"operationId":"createRefund","summary":"Create a refund","description":"Refund a captured charge","tags":["billing"],"parameters":[{"name":"idempotency_key","in":"header","required":true,"schema":{"type":"string"},"description":"Idempotency key"}],"requestBody":{"required":true,"content":{"application/json":{"schema":{"type":"object","required":["charge_id"],"properties":{"charge_id":{"type":"string","description":"Charge to refund"}}}}}}}}}}"#,
        );
        write(
            &dir,
            "notes/article.json",
            r#"{"title":"Refund policy","summary":"How refunds work","body":"Duplicate card charges can be refunded within 30 days."}"#,
        );
        write(
            &dir,
            "events.jsonl",
            "{\"id\":\"evt_1\",\"title\":\"charge.refunded\",\"text\":\"A refund was issued\"}\n{\"title\":\"payout.paid\",\"body\":\"Vendor payout settled\"}\n",
        );
        write(&dir, ".git/secret.json", r#"{"name":"hidden","description":"nope"}"#);
        write(
            &dir,
            "node_modules/pkg/tool.json",
            r#"{"name":"dep","description":"nope"}"#,
        );
        write(&dir, "target/out.json", r#"{"name":"build","description":"nope"}"#);

        let tools = load_tools_path(&dir).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let names: Vec<_> = tools.iter().map(|t| t.qualified_name()).collect();
        assert!(names.iter().any(|n| n == "mcp.create_refund"), "{names:?}");
        assert!(names.iter().any(|n| n == "rpc.list_charges"), "{names:?}");
        assert!(names.iter().any(|n| n == "anthropic.create_payout"), "{names:?}");
        assert!(names.iter().any(|n| n == "openai.freeze_card"), "{names:?}");
        assert!(names.iter().any(|n| n == "billing.createRefund"), "{names:?}");
        assert!(names.iter().any(|n| n == "notes.Refund policy"), "{names:?}");
        assert!(names.iter().any(|n| n == "events.evt_1"), "{names:?}");
        assert!(names.iter().all(|n| !n.contains("hidden") && !n.contains(".dep")));

        let refund = tools.iter().find(|t| t.name == "create_refund").unwrap();
        assert!(refund.params.iter().any(|p| p.name == "charge_id" && p.required && p.ty == "string"));
        assert!(refund.params.iter().any(|p| p.name == "amount" && !p.required));
        let payout = tools.iter().find(|t| t.name == "create_payout").unwrap();
        assert!(payout.params.iter().any(|p| p.name == "vendor_id" && p.required));
        let card = tools.iter().find(|t| t.name == "freeze_card").unwrap();
        assert!(card.params.iter().any(|p| p.name == "card_id" && p.required && p.description == "Card"));
        let api = tools.iter().find(|t| t.name == "createRefund").unwrap();
        assert_eq!(api.namespace, "billing");
        assert!(api.description.contains("Refund a captured charge"));
        assert!(api.params.iter().any(|p| p.name == "idempotency_key" && p.required && p.ty == "string"));
        assert!(api.params.iter().any(|p| p.name == "charge_id" && p.required));
        let note = tools.iter().find(|t| t.name == "Refund policy").unwrap();
        assert!(note.description.contains("Duplicate card charges"));
        assert_eq!(
            tools.iter().map(|t| t.id).collect::<Vec<_>>(),
            (0..tools.len() as u32).collect::<Vec<_>>()
        );
        let anthropic = tools.iter().position(|t| t.name == "create_payout").unwrap();
        let event = tools.iter().position(|t| t.name == "evt_1").unwrap();
        let mcp = tools.iter().position(|t| t.name == "create_refund").unwrap();
        assert!(anthropic < event && event < mcp);
    }

    #[test]
    fn openapi_without_operation_id_uses_method_and_path() {
        let dir = temp_dir("openapi");
        write(
            &dir,
            "spec.json",
            r#"{"swagger":"2.0","paths":{"/v1/refunds/{id}":{"get":{"summary":"Get refund","parameters":[{"name":"id","in":"path","required":true,"type":"string","description":"Refund id"}]}}}}"#,
        );
        let tools = load_tools_path(&dir).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_v1_refunds_id");
        assert_eq!(tools[0].namespace, "v1");
        assert!(tools[0].params.iter().any(|p| p.name == "id" && p.required && p.ty == "string"));
    }

    #[test]
    fn classic_jsonl_namespace_unchanged() {
        let dir = temp_dir("jsonl");
        let p = dir.join("tools.jsonl");
        fs::write(
            &p,
            "{\"id\":\"stripe.create_refund\",\"namespace\":\"stripe\",\"name\":\"create_refund\",\"description\":\"Refund\",\"tags\":[\"payments\"],\"params\":[{\"name\":\"charge_id\",\"type\":\"string\"}]}\n",
        )
        .unwrap();
        let tools = load_tools_jsonl(&p).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(tools[0].namespace, "stripe");
        assert_eq!(tools[0].name, "create_refund");
        assert_eq!(tools[0].key, "stripe.create_refund");
        assert_eq!(tools[0].params[0].name, "charge_id");
        assert!(!tools[0].params[0].required);
    }
}
