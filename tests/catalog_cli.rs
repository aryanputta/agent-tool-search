//! CLI coverage for catalog auto-detection.
use std::fs;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_agent-tool-search")
}

fn write(dir: &std::path::Path, rel: &str, body: &str) {
    let p = dir.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(p, body).unwrap();
}

#[test]
fn query_mixed_directory() {
    let dir = std::env::temp_dir().join(format!(
        "ats-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    write(
        &dir,
        "mcp/tools.json",
        r#"{"result":{"tools":[{"name":"create_refund","description":"Refund a duplicate card charge","inputSchema":{"type":"object","properties":{"charge_id":{"type":"string"}},"required":["charge_id"]}}]}}"#,
    );
    write(
        &dir,
        "openai/fns.json",
        r#"[{"type":"function","function":{"name":"freeze_card","description":"Freeze a suspicious card","parameters":{"type":"object","properties":{"card_id":{"type":"string"}},"required":["card_id"]}}}]"#,
    );
    write(
        &dir,
        "anthropic/tools.json",
        r#"[{"name":"create_payout","description":"Send a vendor payout","input_schema":{"type":"object","required":["vendor_id"],"properties":{"vendor_id":{"type":"string"}}}}]"#,
    );
    write(
        &dir,
        "openapi/spec.json",
        r#"{"openapi":"3.0.3","paths":{"/v1/refunds":{"post":{"operationId":"createRefund","summary":"Create a refund","description":"Refund a captured charge","tags":["billing"],"requestBody":{"content":{"application/json":{"schema":{"type":"object","properties":{"amount":{"type":"number"}}}}}}}}}}"#,
    );
    write(
        &dir,
        "notes/policy.json",
        r#"{"title":"Refund policy","body":"Duplicate card charges can be refunded within 30 days."}"#,
    );
    write(
        &dir,
        "node_modules/hidden.json",
        r#"{"name":"should_not_index","description":"dependency noise"}"#,
    );
    let out = Command::new(bin())
        .args([
            "query",
            "--catalog",
            dir.to_str().unwrap(),
            "--top-k",
            "5",
            "--",
            "refund a duplicate card charge",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout} stderr={stderr}");
    assert!(
        stdout.contains("create_refund") || stdout.contains("createRefund"),
        "{stdout}"
    );
    assert!(!stdout.contains("should_not_index"), "{stdout}");
    fs::remove_dir_all(&dir).unwrap();
}
