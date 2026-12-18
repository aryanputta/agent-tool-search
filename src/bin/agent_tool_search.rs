//! Installable query system: `agent-tool-search query|session|serve|verify|bench`.

use std::collections::HashMap;
use std::env;
use std::io::{self, BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tool_search::core_spec;
use tool_search::dataset::{generate_catalog, labeled_queries};
use tool_search::eval::percentile_us;
use tool_search::hybrid::{HybridIndex, SearchOpts};
use tool_search::jsonl::{self, json_escape, load_tools_path, Json};
use tool_search::schema::Tool;
use tool_search::session::{
    eval_multiturn, CacheStrategy, SessionOpts, ToolSession, TrajTurn, Trajectory,
};

const SAMPLE_JSONL: &str = include_str!("../../data/sample-catalog.jsonl");

fn main() {
    let mut args = env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    match cmd.as_str() {
        "query" => cmd_query(args),
        "session" => cmd_session(args),
        "serve" => cmd_serve(args),
        "verify" => cmd_verify(args),
        "bench" => cmd_bench(args),
        "search" => {
            eprintln!("note: `search` lives on the `tool-search` binary; using `query`.");
            cmd_query(args);
        }
        "-h" | "--help" | "help" => print_help(),
        other => {
            eprintln!("unknown command: {other}");
            print_help();
            std::process::exit(2);
        }
    }
}

fn print_help() {
    eprintln!(
        "agent-tool-search — BM25F + trigram retrieval for MCP tool schemas\n\n\
         Usage:\n  \
         agent-tool-search query [--catalog FILE|DIR] [--namespaces a,b] [--top-k N] [--json] [--] QUERY\n  \
         agent-tool-search session [--mode tail_injected|top_header|naive|domain] [--catalog PATH]\n  \
         agent-tool-search serve [--bind HOST:PORT] [--catalog PATH] [--mcp-stdio]\n  \
         agent-tool-search verify [--skip-c] [--skip-lean]\n  \
         agent-tool-search bench [--tools N] [--turns N] [--dialogue-tokens N] [--top-k N]\n            \
         [--include-search-hop] [--catalog PATH] [--json] [--quick]\n"
    );
}

fn load_catalog(path: Option<&Path>, n_gen: Option<usize>) -> Vec<Tool> {
    if let Some(p) = path {
        return load_tools_path(p).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
    }
    if let Some(n) = n_gen {
        return generate_catalog(n);
    }
    let tmp = std::env::temp_dir().join("ats-sample-catalog.jsonl");
    if std::fs::write(&tmp, SAMPLE_JSONL).is_ok() {
        if let Ok(t) = load_tools_path(&tmp) {
            return t;
        }
    }
    generate_catalog(128)
}

fn parse_csv_list(s: &str) -> Vec<String> {
    s.split(',')
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

fn cmd_query(mut args: impl Iterator<Item = String>) {
    let mut catalog: Option<PathBuf> = None;
    let mut ns: Option<Vec<String>> = None;
    let mut k = 5usize;
    let mut json = false;
    let mut query = String::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--catalog" => catalog = args.next().map(PathBuf::from),
            "--namespaces" => ns = args.next().map(|s| parse_csv_list(&s)),
            "--top-k" | "--k" => k = args.next().and_then(|x| x.parse().ok()).unwrap_or(k),
            "--json" => json = true,
            "--" => {
                query = args.collect::<Vec<_>>().join(" ");
                break;
            }
            _ => {
                if query.is_empty() {
                    query = a;
                } else {
                    query.push(' ');
                    query.push_str(&a);
                }
            }
        }
    }
    if query.is_empty() {
        eprintln!("missing query text");
        std::process::exit(2);
    }
    let tools = load_catalog(catalog.as_deref(), None);
    let idx = HybridIndex::build(&tools);
    let allowed = ns.as_deref();
    let t0 = Instant::now();
    let out = idx.search_ex(
        &query,
        SearchOpts {
            k,
            allowed_namespaces: allowed,
            ..SearchOpts::default()
        },
    );
    let us = t0.elapsed().as_micros();
    if json {
        print!("{{\"query\":{},\"latency_us\":{us},\"abstained\":{},\"confidence\":{:.4},\"hits\":[",
            json_escape(&query),
            if out.abstained { "true" } else { "false" },
            out.confidence
        );
        for (i, h) in out.hits.iter().enumerate() {
            if i > 0 {
                print!(",");
            }
            let t = &tools[h.doc as usize];
            print!(
                "{{\"id\":{},\"namespace\":{},\"score\":{:.6}}}",
                json_escape(&t.qualified_name()),
                json_escape(&t.namespace),
                h.score
            );
        }
        println!("]}}");
        return;
    }
    println!("query: {query}");
    println!(
        "catalog: {}  latency: {us} µs  confidence: {:.3}  abstained: {}",
        tools.len(),
        out.confidence,
        out.abstained
    );
    for (i, h) in out.hits.iter().enumerate() {
        let t = &tools[h.doc as usize];
        println!(
            "  {:>2}.  {:<36}  {:>8.4}  {}",
            i + 1,
            t.qualified_name(),
            h.score,
            t.description
        );
    }
}

fn cmd_session(mut args: impl Iterator<Item = String>) {
    let mut catalog: Option<PathBuf> = None;
    let mut mode = CacheStrategy::TailInjected;
    let mut k = 5usize;
    let mut script: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--catalog" => catalog = args.next().map(PathBuf::from),
            "--mode" => {
                mode = args
                    .next()
                    .as_deref()
                    .and_then(CacheStrategy::parse)
                    .unwrap_or(mode);
            }
            "--top-k" | "--k" => k = args.next().and_then(|x| x.parse().ok()).unwrap_or(k),
            "--script" => script = args.next().map(PathBuf::from),
            other => {
                eprintln!("unknown flag {other}");
                std::process::exit(2);
            }
        }
    }
    let tools = load_catalog(catalog.as_deref(), None);
    let idx = HybridIndex::build(&tools);
    let opts = SessionOpts {
        k,
        mode,
        ..SessionOpts::default()
    };
    let mut sess = if mode == CacheStrategy::TailInjected {
        ToolSession::tail_injected("cli", opts)
    } else {
        ToolSession::new("cli", opts)
    };
    println!("session mode={} catalog={}", mode.as_str(), tools.len());
    let queries: Vec<String> = if let Some(p) = script {
        std::fs::read_to_string(p)
            .unwrap_or_default()
            .lines()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    } else if atty_stdin() {
        println!("enter queries (empty line to quit):");
        let stdin = io::stdin();
        let mut v = Vec::new();
        for line in stdin.lock().lines() {
            let Ok(l) = line else { break };
            let l = l.trim().to_string();
            if l.is_empty() {
                break;
            }
            v.push(l);
        }
        v
    } else {
        io::stdin()
            .lock()
            .lines()
            .map_while(Result::ok)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    };
    let mut t2 = 0usize;
    let mut hits = 0usize;
    for q in queries {
        let st = sess.search_turn(&tools, &idx, &q);
        if st.turn_index > 1 {
            t2 += 1;
            if st.cache.prefix_cache_hit {
                hits += 1;
            }
        }
        let pct = if t2 == 0 {
            0.0
        } else {
            100.0 * hits as f64 / t2 as f64
        };
        println!(
            "turn {}  pfx={}  tool_pfx={}  new={}  loaded={}  cum_hit%={:.1}  write={}  read={}  anth=${:.6}",
            st.turn_index,
            st.cache.prefix_cache_hit,
            st.cache.tool_block_prefix_hit,
            st.appended.len(),
            st.loaded.len(),
            pct,
            st.cache.cache_write_tokens,
            st.cache.cached_read_tokens,
            st.cache.anthropic_usd
        );
        for id in &st.appended {
            println!("    + {}", tools[*id as usize].qualified_name());
        }
    }
}

fn atty_stdin() -> bool {
    Command::new("sh")
        .args(["-c", "test -t 0"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn cmd_serve(mut args: impl Iterator<Item = String>) {
    let mut bind = "127.0.0.1:8788".to_string();
    let mut catalog: Option<PathBuf> = None;
    let mut mcp = false;
    let mut n = 256usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--bind" => bind = args.next().unwrap_or(bind),
            "--catalog" => catalog = args.next().map(PathBuf::from),
            "--mcp-stdio" => mcp = true,
            "--n" => n = args.next().and_then(|x| x.parse().ok()).unwrap_or(n),
            other => {
                eprintln!("unknown flag {other}");
                std::process::exit(2);
            }
        }
    }
    let tools = load_catalog(catalog.as_deref(), if catalog.is_none() { Some(n) } else { None });
    let idx = HybridIndex::build(&tools);
    if mcp {
        mcp_stdio(&tools, &idx);
        return;
    }
    http_serve(&bind, tools, idx);
}

fn mcp_stdio(tools: &[Tool], idx: &HybridIndex) {
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(v) = jsonl::parse_json(line) else {
            println!("{{\"jsonrpc\":\"2.0\",\"error\":{{\"code\":-32700,\"message\":\"parse error\"}},\"id\":null}}");
            continue;
        };
        let id = v.get("id").and_then(|x| match x {
            Json::Num(n) => Some(n.to_string()),
            Json::Str(s) => Some(s.clone()),
            Json::Null => None,
            _ => None,
        });
        let method = v.get("method").and_then(Json::as_str).unwrap_or("");
        let resp = match method {
            "initialize" => format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"agent-tool-search\",\"version\":\"0.1.0\"}}}}}}",
                id_json(&id)
            ),
            "notifications/initialized" => continue,
            "tools/list" => format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"tools\":[{{\"name\":\"tool_search\",\"description\":\"Retrieve callable tool schemas by natural-language query.\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"query\":{{\"type\":\"string\"}},\"top_k\":{{\"type\":\"integer\"}},\"namespaces\":{{\"type\":\"array\",\"items\":{{\"type\":\"string\"}}}}}},\"required\":[\"query\"]}}}}]}}}}",
                id_json(&id)
            ),
            "tools/call" => {
                let params = v.get("params");
                let name = params
                    .and_then(|p| p.get("name"))
                    .and_then(Json::as_str)
                    .unwrap_or("");
                let args = params.and_then(|p| p.get("arguments"));
                if name != "tool_search" && name != "search" {
                    format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32601,\"message\":\"unknown tool\"}}}}",
                        id_json(&id)
                    )
                } else {
                    let q = args
                        .and_then(|a| a.get("query"))
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let k = args
                        .and_then(|a| a.get("top_k"))
                        .and_then(Json::as_u64)
                        .unwrap_or(5) as usize;
                    let out = idx.search(q, k.max(1));
                    let mut text = String::new();
                    for (doc, score) in &out {
                        let t = &tools[*doc as usize];
                        text.push_str(&format!("{} {:.4}\n", t.qualified_name(), score));
                    }
                    format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":{}}}]}}}}",
                        id_json(&id),
                        json_escape(&text)
                    )
                }
            }
            "ping" => format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{}}}}", id_json(&id)),
            _ => format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32601,\"message\":\"method not found\"}}}}",
                id_json(&id)
            ),
        };
        println!("{resp}");
        let _ = io::stdout().flush();
    }
}

fn id_json(id: &Option<String>) -> String {
    match id {
        None => "null".into(),
        Some(s) if s.chars().all(|c| c.is_ascii_digit() || c == '.' || c == '-') => s.clone(),
        Some(s) => json_escape(s),
    }
}

struct App {
    tools: Vec<Tool>,
    idx: HybridIndex,
    sessions: Mutex<HashMap<String, ToolSession>>,
}

fn http_serve(bind: &str, tools: Vec<Tool>, idx: HybridIndex) {
    let app = Arc::new(App {
        tools,
        idx,
        sessions: Mutex::new(HashMap::new()),
    });
    eprintln!("agent-tool-search serve  http://{bind}  catalog={}", app.tools.len());
    let listener = TcpListener::bind(bind).expect("bind");
    for s in listener.incoming() {
        match s {
            Ok(stream) => {
                let app = Arc::clone(&app);
                std::thread::spawn(move || {
                    if let Err(e) = handle_http(stream, &app) {
                        eprintln!("http: {e}");
                    }
                });
            }
            Err(e) => eprintln!("accept: {e}"),
        }
    }
}

fn handle_http(mut s: TcpStream, app: &App) -> io::Result<()> {
    s.set_read_timeout(Some(std::time::Duration::from_secs(30)))?;
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = s.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
        if buf.len() > 1_000_000 {
            break;
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.split("\r\n");
    let req = lines.next().unwrap_or("");
    let mut parts = req.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");
    let mut content_len = 0usize;
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some(v) = line.strip_prefix("Content-Length:") {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let header_end = text.find("\r\n\r\n").map(|i| i + 4).unwrap_or(text.len());
    let mut body = buf.get(header_end..).unwrap_or(&[]).to_vec();
    while body.len() < content_len {
        let n = s.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    let body_s = String::from_utf8_lossy(&body);
    let (code, ctype, payload) = route(method, path, &body_s, app);
    let resp = format!(
        "HTTP/1.1 {code}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    s.write_all(resp.as_bytes())?;
    s.write_all(&payload)?;
    Ok(())
}

fn route(method: &str, path: &str, body: &str, app: &App) -> (&'static str, &'static str, Vec<u8>) {
    if method == "GET" && (path == "/health" || path == "/v1/health") {
        return ("200 OK", "application/json", b"{\"ok\":true}".to_vec());
    }
    if method == "POST" && path == "/v1/search" {
        return search_json(body, app);
    }
    if method == "POST" && path.starts_with("/v1/sessions/") && path.ends_with("/search") {
        let id = path
            .trim_start_matches("/v1/sessions/")
            .trim_end_matches("/search")
            .trim_matches('/');
        return session_search(id, body, app);
    }
    (
        "404 Not Found",
        "application/json",
        b"{\"error\":\"not found\"}".to_vec(),
    )
}

fn search_json(body: &str, app: &App) -> (&'static str, &'static str, Vec<u8>) {
    let v = jsonl::parse_json(body).unwrap_or(Json::Obj(vec![]));
    let q = v
        .get("query")
        .or_else(|| v.get("q"))
        .and_then(Json::as_str)
        .unwrap_or("");
    let k = v
        .get("top_k")
        .or_else(|| v.get("k"))
        .and_then(Json::as_u64)
        .unwrap_or(5) as usize;
    let ns: Option<Vec<String>> = v.get("namespaces").and_then(|x| match x {
        Json::Arr(xs) => Some(
            xs.iter()
                .filter_map(Json::as_str)
                .map(|s| s.to_string())
                .collect(),
        ),
        Json::Str(s) => Some(parse_csv_list(s)),
        _ => None,
    });
    let t0 = Instant::now();
    let out = app.idx.search_ex(
        q,
        SearchOpts {
            k: k.max(1),
            allowed_namespaces: ns.as_deref(),
            ..SearchOpts::default()
        },
    );
    let us = t0.elapsed().as_micros();
    let mut s = format!(
        "{{\"latency_us\":{us},\"abstained\":{},\"confidence\":{:.4},\"hits\":[",
        if out.abstained { "true" } else { "false" },
        out.confidence
    );
    for (i, h) in out.hits.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let t = &app.tools[h.doc as usize];
        s.push_str(&format!(
            "{{\"id\":{},\"namespace\":{},\"score\":{:.6}}}",
            json_escape(&t.qualified_name()),
            json_escape(&t.namespace),
            h.score
        ));
    }
    s.push_str("]}");
    ("200 OK", "application/json", s.into_bytes())
}

fn session_search(id: &str, body: &str, app: &App) -> (&'static str, &'static str, Vec<u8>) {
    let v = jsonl::parse_json(body).unwrap_or(Json::Obj(vec![]));
    let q = v
        .get("query")
        .or_else(|| v.get("q"))
        .and_then(Json::as_str)
        .unwrap_or("");
    let mode = v
        .get("mode")
        .and_then(Json::as_str)
        .and_then(CacheStrategy::parse)
        .unwrap_or(CacheStrategy::TailInjected);
    let k = v.get("top_k").and_then(Json::as_u64).unwrap_or(5) as usize;
    let mut map = app.sessions.lock().unwrap();
    let sess = map.entry(id.to_string()).or_insert_with(|| {
        let opts = SessionOpts {
            k,
            mode,
            ..SessionOpts::default()
        };
        if mode == CacheStrategy::TailInjected {
            ToolSession::tail_injected(id, opts)
        } else {
            ToolSession::new(id, opts)
        }
    });
    let st = sess.search_turn(&app.tools, &app.idx, q);
    let s = format!(
        "{{\"turn\":{},\"prefix_hit\":{},\"new\":{},\"loaded\":{},\"latency_us\":{}}}",
        st.turn_index,
        st.cache.prefix_cache_hit,
        st.appended.len(),
        st.loaded.len(),
        st.latency_us
    );
    ("200 OK", "application/json", s.into_bytes())
}

fn cmd_verify(args: impl Iterator<Item = String>) {
    let mut skip_c = false;
    let mut skip_lean = false;
    for a in args {
        match a.as_str() {
            "--skip-c" => skip_c = true,
            "--skip-lean" => skip_lean = true,
            _ => {}
        }
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut failed = 0i32;

    eprintln!("== rust tests ==");
    let st = Command::new("cargo")
        .args(["test", "--release", "--lib", "--", "--test-threads=4"])
        .current_dir(&root)
        .status();
    match st {
        Ok(s) if s.success() => eprintln!("ok cargo test --release --lib"),
        _ => {
            eprintln!("FAIL cargo test");
            failed += 1;
        }
    }

    let spec_path = root.join("spec/diff_vectors.txt");
    let rust_out = core_spec::spec_file_to_string(&spec_path).unwrap_or_default();
    eprintln!("== rust spec ==");
    {
        let mut stdout = io::stdout().lock();
        let _ = stdout.write_all(rust_out.as_bytes());
        let _ = stdout.flush();
    }

    if !skip_c {
        eprintln!("== c11 sanitizer tests ==");
        let st = Command::new("make")
            .args(["-C", "c", "CC=gcc", "test"])
            .current_dir(&root)
            .status();
        match st {
            Ok(s) if s.success() => eprintln!("ok make -C c test"),
            _ => {
                eprintln!("FAIL c tests (is gcc available?)");
                failed += 1;
            }
        }
        let cbin = root.join("c/ats-c");
        if cbin.exists() {
            let o = Command::new(&cbin)
                .args(["spec", spec_path.to_str().unwrap()])
                .output();
            if let Ok(o) = o {
                let c_out = String::from_utf8_lossy(&o.stdout);
                match core_spec::spec_eq(&rust_out, &c_out) {
                    Ok(()) => eprintln!("ok rust ↔ c spec"),
                    Err(e) => {
                        eprintln!("FAIL rust ↔ c spec: {e}");
                        failed += 1;
                    }
                }
            }
        }
    }

    if !skip_lean {
        eprintln!("== lean 4 ==");
        let lake = which("lake");
        if let Some(lake) = lake {
            let st = Command::new(&lake)
                .arg("build")
                .current_dir(root.join("proofs"))
                .status();
            match st {
                Ok(s) if s.success() => eprintln!("ok lake build"),
                _ => {
                    eprintln!("FAIL lake build");
                    failed += 1;
                }
            }
            let exe = root.join("proofs/.lake/build/bin/verify-spec");
            if exe.exists() {
                let o = Command::new(&exe)
                    .arg(spec_path.to_str().unwrap())
                    .output();
                if let Ok(o) = o {
                    let l_out = String::from_utf8_lossy(&o.stdout);
                    match core_spec::spec_eq(&rust_out, &l_out) {
                        Ok(()) => eprintln!("ok rust ↔ lean spec"),
                        Err(e) => {
                            eprintln!("FAIL rust ↔ lean spec: {e}");
                            failed += 1;
                        }
                    }
                }
            }
        } else {
            eprintln!("lake not on PATH — skip Lean 4 (install elan / leanprover)");
        }
    }

    if failed > 0 {
        eprintln!("verify: {failed} failure(s)");
        std::process::exit(1);
    }
    eprintln!("verify: all checks passed");
}

fn which(name: &str) -> Option<PathBuf> {
    env::var_os("PATH").and_then(|p| {
        env::split_paths(&p).find_map(|d| {
            let c = d.join(name);
            if c.is_file() {
                Some(c)
            } else {
                None
            }
        })
    })
}

fn cmd_bench(mut args: impl Iterator<Item = String>) {
    let mut n_tools = 128usize;
    let mut turns = 8usize;
    let mut dialogue = 80usize;
    let mut k = 5usize;
    let mut hop = false;
    let mut catalog: Option<PathBuf> = None;
    let mut json = false;
    let mut quick = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--tools" | "--n" => n_tools = args.next().and_then(|x| x.parse().ok()).unwrap_or(n_tools),
            "--turns" => turns = args.next().and_then(|x| x.parse().ok()).unwrap_or(turns),
            "--dialogue-tokens" => {
                dialogue = args.next().and_then(|x| x.parse().ok()).unwrap_or(dialogue)
            }
            "--top-k" | "--k" => k = args.next().and_then(|x| x.parse().ok()).unwrap_or(k),
            "--include-search-hop" => hop = true,
            "--catalog" => catalog = args.next().map(PathBuf::from),
            "--json" => json = true,
            "--quick" => {
                quick = true;
                n_tools = n_tools.min(64);
                turns = turns.min(4);
            }
            other => {
                eprintln!("unknown flag {other}");
                std::process::exit(2);
            }
        }
    }
    let mut tools = load_catalog(catalog.as_deref(), Some(n_tools));
    if catalog.is_none() && tools.len() != n_tools {
        tools = generate_catalog(n_tools);
    }
    let n = tools.len();
    let t_build = Instant::now();
    let idx = HybridIndex::build(&tools);
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    let qs: Vec<String> = if labeled_queries().is_empty() {
        vec!["refund a duplicate card charge".into()]
    } else {
        labeled_queries()
            .iter()
            .map(|q| q.text.to_string())
            .collect()
    };
    let warmup = if quick { 1 } else { 4 };
    let iters = if quick { 3 } else { 12 };
    let mut lat = Vec::new();
    for _ in 0..warmup {
        let _ = idx.search(&qs[0], k);
    }
    let wall = Instant::now();
    for _ in 0..iters {
        for q in &qs {
            let t0 = Instant::now();
            let _ = idx.search(q, k);
            lat.push(t0.elapsed().as_micros() as u64);
        }
    }
    let wall_s = wall.elapsed().as_secs_f64().max(1e-9);
    let qps = lat.len() as f64 / wall_s;
    let p50 = percentile_us(lat.clone(), 50.0);
    let p95 = percentile_us(lat.clone(), 95.0);
    let p99 = percentile_us(lat.clone(), 99.0);

    let pad = if dialogue == 0 {
        String::new()
    } else {
        format!(" {}", "lorem ".repeat(dialogue / 2 + 1))
    };
    let mut traj = Vec::new();
    let cycle = [
        "refund a duplicate card charge",
        "open a github pull request",
        "k8s rollout restart the payments deploy",
        "send a slack message",
        "freeze suspicious vendor payout",
    ];
    let mut turns_v = Vec::new();
    for t in 0..turns {
        let q = format!("{}{}", cycle[t % cycle.len()], pad);
        turns_v.push(TrajTurn {
            query: q,
            relevant: Vec::new(),
        });
    }
    traj.push(Trajectory {
        id: "builtin".into(),
        turns: turns_v,
    });

    let modes = [
        CacheStrategy::NaivePerTurn,
        CacheStrategy::AppendOnly,
        CacheStrategy::DomainPartitioned,
        CacheStrategy::TailInjected,
    ];
    let mut reports = Vec::new();
    for m in modes {
        let mut opts = SessionOpts {
            k,
            mode: m,
            ..SessionOpts::default()
        };
        if hop && m == CacheStrategy::TailInjected {
            // search-hop is already in the tail-injected prompt as <|tool_result|>;
            // extra hop is modeled by a longer frozen header comment.
            opts.system_prompt.push_str(
                "<!-- search-hop: invoke tool_search.search every turn before acting -->\n",
            );
        }
        reports.push(eval_multiturn(&tools, &idx, &traj, opts));
    }

    if json {
        println!(
            "{{\"tools\":{n},\"build_ms\":{build_ms:.3},\"p50_us\":{p50},\"p95_us\":{p95},\"p99_us\":{p99},\"qps\":{qps:.1},\"turns\":{turns},\"dialogue_tokens\":{dialogue}}}"
        );
        return;
    }

    println!("agent-tool-search bench");
    println!(
        "  catalog={n}  build={build_ms:.1} ms  query p50/p95/p99={p50}/{p95}/{p99} µs  QPS={qps:.0}"
    );
    println!(
        "  turns={turns}  dialogue~{dialogue} tok/turn  include_search_hop={hop}"
    );
    println!(
        "  {:<28} {:>10} {:>12} {:>12} {:>14}",
        "strategy", "pfx hit%", "uncached/s", "Anth $/1k", "OpenAI $/1k"
    );
    for r in &reports {
        println!(
            "  {:<28} {:>9.1}% {:>12.0} {:>14.4} {:>14.4}",
            r.strategy,
            r.prefix_hit_rate_pct(),
            r.per_session_uncached(),
            r.usd_per_1000_sessions_anthropic(),
            r.usd_per_1000_sessions_openai()
        );
    }
    println!(
        "  notes: 0-dialogue short chats can make TailInjected more expensive than Naive"
    );
    println!(
        "         because of search-hop overhead; multi-turn dialogue favors TailInjected."
    );

    let cbin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c/ats-c");
    if cbin.exists() {
        println!("  C11 engine:");
        let _ = Command::new(cbin).args(["bench", "--turns", &turns.to_string()]).status();
    }
}
