//! MCP / OpenAPI-style tool schema used as the retrieval document.

use std::fmt::Write as _;

/// One JSON-schema parameter on a tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolParam {
    pub name: String,
    pub ty: String,
    pub description: String,
    pub required: bool,
}

/// A callable tool exposed by an MCP server or OpenAPI integration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tool {
    /// Stable dense id within a catalog (0..n).
    pub id: u32,
    /// MCP server / OpenAPI namespace (`stripe`, `github`, `ramp`).
    pub namespace: String,
    /// Tool name within the namespace (`create_refund`).
    pub name: String,
    pub description: String,
    pub params: Vec<ToolParam>,
    pub tags: Vec<String>,
    /// Estimated prompt tokens if this tool's JSON schema is injected.
    pub schema_tokens: u32,
    /// Stable corpus id used by public-dataset qrels (`apibank_tool_33`).
    pub key: String,
}

impl Tool {
    pub fn qualified_name(&self) -> String {
        format!("{}.{}", self.namespace, self.name)
    }

    /// Compact JSON matching what an agent runtime would dump into the prompt.
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(256 + self.description.len());
        s.push('{');
        write_json_str(&mut s, "id");
        s.push(':');
        write_json_str(&mut s, &self.qualified_name());
        s.push(',');
        write_json_str(&mut s, "namespace");
        s.push(':');
        write_json_str(&mut s, &self.namespace);
        s.push(',');
        write_json_str(&mut s, "name");
        s.push(':');
        write_json_str(&mut s, &self.name);
        s.push(',');
        write_json_str(&mut s, "description");
        s.push(':');
        write_json_str(&mut s, &self.description);
        s.push(',');
        write_json_str(&mut s, "tags");
        s.push('[');
        for (i, t) in self.tags.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_json_str(&mut s, t);
        }
        s.push_str("],\"parameters\":{\"type\":\"object\",\"properties\":{");
        for (i, p) in self.params.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_json_str(&mut s, &p.name);
            s.push_str(":{\"type\":");
            write_json_str(&mut s, &p.ty);
            s.push_str(",\"description\":");
            write_json_str(&mut s, &p.description);
            s.push('}');
        }
        s.push_str("},\"required\":[");
        let mut first = true;
        for p in &self.params {
            if p.required {
                if !first {
                    s.push(',');
                }
                first = false;
                write_json_str(&mut s, &p.name);
            }
        }
        s.push_str("]}}");
        s
    }

    /// GPT-style token estimate: ceil(chars / 4), minimum 8.
    pub fn estimate_tokens(json: &str) -> u32 {
        ((json.len() as u32 + 3) / 4).max(8)
    }

    pub fn finalize_tokens(&mut self) {
        let json = self.to_json();
        self.schema_tokens = Self::estimate_tokens(&json);
    }
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_shape() {
        let mut t = Tool {
            id: 0,
            namespace: "stripe".into(),
            name: "create_refund".into(),
            description: "Refund a charge".into(),
            params: vec![ToolParam {
                name: "charge_id".into(),
                ty: "string".into(),
                description: "Charge to reverse".into(),
                required: true,
            }],
            tags: vec!["payments".into()],
            schema_tokens: 0,
            key: String::new(),
        };
        t.finalize_tokens();
        if t.key.is_empty() {
            t.key = t.qualified_name();
        }
        let j = t.to_json();
        assert!(j.contains("\"name\":\"create_refund\""));
        assert!(j.contains("charge_id"));
        assert!(t.schema_tokens >= 8);
    }
}
