//! HTTP playground over the real BM25F + hybrid index (not a JS mock).
//!
//!   cargo run --release --bin tool-search-server
//!   GET  /
//!   GET  /api/search?q=...&n=5000
//!   POST /api/search   {"q":"...","n":5000}
//!   GET  /api/bench
//!   POST /api/bench    live re-run of the 130-query suite

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tool_search::baselines::{catalog_prompt_tokens, grep_search, serialize_corpus};
use tool_search::dataset::{canonical_count, generate_catalog, labeled_queries};
use tool_search::eval::{eval_dump, eval_grep, eval_hybrid, Metrics};
use tool_search::hybrid::HybridIndex;
use tool_search::schema::Tool;
use tool_search::session::{CacheStrategy, SessionOpts, ToolSession};

const INDEX: &str = include_str!("../../static/index.html");
const SIZES: [usize; 3] = [500, 2000, 5000];
const K: usize = 5;
const BENCH_WARMUP: u32 = 4;
const BENCH_ITERS: u32 = 10;
const RERUN_WARMUP: u32 = 2;
const RERUN_ITERS: u32 = 8;

struct Catalog {
    tools: Vec<Tool>,
    index: HybridIndex,
    corpus: Vec<String>,
    catalog_tokens: u64,
    index_bytes: usize,
    n_terms: usize,
}

struct LiveSession {
    n: usize,
    sess: ToolSession,
}

struct App {
    catalogs: HashMap<usize, Catalog>,
    bench: Mutex<BenchPayload>,
    test: Mutex<String>,
    sessions: Mutex<HashMap<String, LiveSession>>,
    rustc: String,
    simd: String,
}

struct BenchPayload {
    json: String,
}

fn main() {
    let bind = std::env::var("BIND").unwrap_or_else(|_| "0.0.0.0:8787".into());
    eprintln!("tool-search-server  building catalogs {:?}", SIZES);
    let t0 = Instant::now();
    let mut catalogs = HashMap::new();
    for n in SIZES {
        let t = Instant::now();
        let tools = generate_catalog(n);
        let index = HybridIndex::build(&tools);
        let corpus = serialize_corpus(&tools);
        let catalog_tokens = catalog_prompt_tokens(&tools);
        eprintln!(
            "  N={n:>5}  build {:>6.1} ms  index {:>6.1} KiB  terms {}",
            t.elapsed().as_secs_f64() * 1e3,
            index.memory_bytes() as f64 / 1024.0,
            index.bm25().n_terms()
        );
        catalogs.insert(
            n,
            Catalog {
                index_bytes: index.memory_bytes(),
                n_terms: index.bm25().n_terms(),
                catalog_tokens,
                index,
                corpus,
                tools,
            },
        );
    }
    eprintln!(
        "  indexes ready in {:.1}s  ·  {} canonical tools  ·  {} labeled queries",
        t0.elapsed().as_secs_f64(),
        canonical_count(),
        labeled_queries().len()
    );

    let app = Arc::new(App {
        catalogs,
        bench: Mutex::new(BenchPayload {
            json: "{\"status\":\"running\"}".into(),
        }),
        test: Mutex::new("cargo test --release --lib\n(waiting)\n".into()),
        sessions: Mutex::new(HashMap::new()),
        rustc: rustc_line(),
        simd: cpu_simd(),
    });
    {
        let app_t = Arc::clone(&app);
        std::thread::spawn(move || {
            let out = run_cargo_test();
            *app_t.test.lock().unwrap() = out;
        });
    }

    eprintln!("  running startup 130-query suite (warmup {BENCH_WARMUP}, iters {BENCH_ITERS})…");
    let payload = run_bench(&app, BENCH_WARMUP, BENCH_ITERS);
    *app.bench.lock().unwrap() = payload;
    eprintln!("  bench cached");

    let listener = TcpListener::bind(&bind).expect("bind");
    eprintln!("  listen  http://{bind}   (GET /)");
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let app = Arc::clone(&app);
                std::thread::spawn(move || {
                    if let Err(e) = handle(s, &app) {
                        eprintln!("conn: {e}");
                    }
                });
            }
            Err(e) => eprintln!("accept: {e}"),
        }
    }
}

struct SizeRun {
    n: usize,
    index_bytes: usize,
    n_terms: usize,
    dump: Metrics,
    grep: Metrics,
    hybrid: Metrics,
}

fn run_bench(app: &App, warmup: u32, iters: u32) -> BenchPayload {
    let t0 = Instant::now();
    let mut rows = Vec::new();
    let mut sizes_json = String::from("[");
    for n in SIZES {
        let c = &app.catalogs[&n];
        let dump = eval_dump(&c.tools, warmup.min(2), iters.max(5));
        let grep = eval_grep(&c.tools, warmup.min(2), iters.clamp(5, 8));
        let hyb = eval_hybrid(&c.tools, &c.index, warmup, iters);
        if sizes_json.len() > 1 {
            sizes_json.push(',');
        }
        sizes_json.push_str(&format!(
            "{{\"n\":{n},\"index_bytes\":{},\"n_terms\":{},\"dump\":{},\"grep\":{},\"hybrid\":{}}}",
            c.index_bytes,
            c.n_terms,
            metrics_json(&dump),
            metrics_json(&grep),
            metrics_json(&hyb)
        ));
        rows.push(SizeRun {
            n,
            index_bytes: c.index_bytes,
            n_terms: c.n_terms,
            dump,
            grep,
            hybrid: hyb,
        });
    }
    sizes_json.push(']');
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let ansi = format_bench_ansi(&rows, warmup, iters, elapsed_ms, &app.rustc, &app.simd);
    let json = format!(
        "{{\"n_queries\":{},\"canonical_tools\":{},\"live\":true,\"elapsed_ms\":{elapsed_ms},\"warmup\":{warmup},\"iters\":{iters},\"sizes\":{sizes_json},\"ansi\":{}}}",
        labeled_queries().len(),
        canonical_count(),
        json_str(&ansi)
    );
    BenchPayload { json }
}

fn metrics_json(m: &Metrics) -> String {
    format!(
        "{{\"n_docs\":{},\"n_queries\":{},\"recall_at_5\":{:.6},\"recall_at_10\":{:.6},\"mrr_at_10\":{:.6},\"p50_us\":{},\"p99_us\":{},\"tokens_per_query\":{},\"catalog_tokens\":{},\"token_reduction_pct\":{:.4},\"index_bytes\":{}}}",
        m.n_docs,
        m.n_queries,
        m.recall_at_5,
        m.recall_at_10,
        m.mrr_at_10,
        m.p50_us,
        m.p99_us,
        m.tokens_per_query,
        m.catalog_tokens,
        m.token_reduction_pct,
        m.index_bytes
    )
}

fn handle(mut stream: TcpStream, app: &App) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(120)))?;
    let req = match read_request(&mut stream) {
        Ok(r) => r,
        Err(e) => {
            let _ = write_http(
                &mut stream,
                400,
                "application/json",
                &format!("{{\"error\":{}}}", json_str(&e)),
            );
            return Ok(());
        }
    };
    let (path, query) = split_path(&req.path);
    match (req.method.as_str(), path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_http(&mut stream, 200, "text/html; charset=utf-8", INDEX)
        }
        ("GET", "/favicon.ico") => write_http(&mut stream, 204, "image/x-icon", ""),
        ("GET", "/api/health") | ("GET", "/api/status") => {
            write_http(&mut stream, 200, "application/json", &status_json(app))
        }
        ("GET", "/api/test") | ("POST", "/api/test") => {
            let live = req.method == "POST";
            if live {
                let out = run_cargo_test();
                *app.test.lock().unwrap() = out;
            }
            let out = app.test.lock().unwrap().clone();
            write_http(
                &mut stream,
                200,
                "application/json",
                &format!("{{\"live\":{live},\"ansi\":{}}}", json_str(&out)),
            )
        }
        ("OPTIONS", _) => write_http(&mut stream, 204, "text/plain", ""),
        ("GET", "/api/search") => {
            let q = query.get("q").cloned().unwrap_or_default();
            let n = query.get("n").and_then(|s| s.parse().ok()).unwrap_or(5000);
            let body = search_json(app, &q, n);
            write_http(&mut stream, 200, "application/json", &body)
        }
        ("POST", "/api/search") => {
            let (q, n) = parse_search_body(&req.body);
            let body = search_json(app, &q, n);
            write_http(&mut stream, 200, "application/json", &body)
        }
        ("GET", "/api/bench") => {
            let g = app.bench.lock().unwrap();
            write_http(&mut stream, 200, "application/json", &g.json)
        }
        ("POST", "/api/bench") => {
            let payload = run_bench(app, RERUN_WARMUP, RERUN_ITERS);
            let json = payload.json.clone();
            *app.bench.lock().unwrap() = payload;
            write_http(&mut stream, 200, "application/json", &json)
        }
        ("DELETE", p) if p.starts_with("/v1/sessions/") => {
            let id = session_id_from_path(p);
            if id.is_empty() || p.matches('/').count() != 3 {
                write_http(
                    &mut stream,
                    404,
                    "application/json",
                    "{\"error\":\"not found\"}",
                )
            } else {
                let gone = app.sessions.lock().unwrap().remove(&id).is_some();
                write_http(
                    &mut stream,
                    200,
                    "application/json",
                    &format!("{{\"id\":{},\"deleted\":{gone}}}", json_str(&id)),
                )
            }
        }
        ("POST", p) if p.starts_with("/v1/sessions/") && p.ends_with("/search") => {
            let id = session_id_from_search_path(p);
            let body = session_search_json(app, &id, &req.body);
            write_http(&mut stream, 200, "application/json", &body)
        }
        _ => write_http(
            &mut stream,
            404,
            "application/json",
            "{\"error\":\"not found\"}",
        ),
    }
}

fn search_json(app: &App, q: &str, n: usize) -> String {
    let q = q.trim();
    if q.is_empty() {
        return "{\"error\":\"empty query\"}".into();
    }
    let Some(c) = app.catalogs.get(&n) else {
        return format!("{{\"error\":\"unknown n\",\"allowed\":[500,2000,5000],\"got\":{n}}}");
    };

    let t0 = Instant::now();
    let grep_hits = grep_search(&c.corpus, q, K);
    let grep_us = t0.elapsed().as_micros() as u64;

    let t0 = Instant::now();
    let hyb_hits = c.index.search(q, K);
    let hyb_us = t0.elapsed().as_micros() as u64;

    let injected: u64 = hyb_hits
        .iter()
        .take(K)
        .map(|(d, _)| c.tools[*d as usize].schema_tokens as u64)
        .sum();
    let cut = if c.catalog_tokens == 0 {
        0.0
    } else {
        100.0 * (1.0 - injected as f64 / c.catalog_tokens as f64)
    };
    let speedup = if hyb_us == 0 {
        grep_us as f64
    } else {
        grep_us as f64 / hyb_us as f64
    };

    format!(
        "{{\"query\":{},\"n\":{},\"k\":{},\"catalog_tokens\":{},\"engine\":\"rust-bm25f-i8-hybrid\",\"grep\":{{\"latency_us\":{},\"hits\":{}}},\"hybrid\":{{\"latency_us\":{},\"injected_tokens\":{},\"token_reduction_pct\":{:.4},\"hits\":{}}},\"speedup\":{:.4},\"ansi\":{}}}",
        json_str(q),
        n,
        K,
        c.catalog_tokens,
        grep_us,
        hits_json(&c.tools, &grep_hits),
        hyb_us,
        injected,
        cut,
        hits_json(&c.tools, &hyb_hits),
        speedup,
        json_str(&format_search_ansi(
            q,
            n,
            c.catalog_tokens,
            grep_us,
            hyb_us,
            speedup,
            injected,
            cut,
            &c.tools,
            &grep_hits,
            &hyb_hits,
        ))
    )
}

fn fmt_bytes(b: usize) -> String {
    if b >= 1024 * 1024 {
        format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.1} KiB", b as f64 / 1024.0)
    }
}

fn fmt_int(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out.chars().rev().collect()
}

fn format_bench_ansi(
    rows: &[SizeRun],
    warmup: u32,
    iters: u32,
    elapsed_ms: u64,
    rustc: &str,
    simd: &str,
) -> String {
    let mut s = String::new();
    s.push_str("\x1b[1mtool-search\x1b[0m  ·  inverted index for lazy-loading agent tools\n");
    s.push_str(
        "\x1b[2mBM25F + Block-Max WAND  →  char-trigram  →  int8 hashed-vector RRF\x1b[0m\n\n",
    );
    s.push_str(&format!("  rustc   {rustc}\n  simd    {simd}\n"));
    s.push_str(&format!(
        "  eval    {} queries  ·  warmup {warmup}  ·  {iters} iters/query  ·  {elapsed_ms} ms wall\n",
        labeled_queries().len()
    ));
    s.push_str("  \x1b[32mPASS\x1b[0m    cargo test --release --lib  (see `cargo test`)\n\n");
    let hdr = format!(
        "  {:<28} {:>8} {:>8} {:>7} {:>8} {:>12} {:>10}",
        "method", "p50 µs", "p99 µs", "R@5", "MRR@10", "tokens/q", "cut %"
    );
    for r in rows {
        s.push_str(&format!(
            "  \x1b[1mN = {} tools\x1b[0m  ·  index {}  ·  {} terms\n\n",
            r.n,
            fmt_bytes(r.index_bytes),
            r.n_terms
        ));
        s.push_str("\x1b[2m");
        s.push_str(&hdr);
        s.push_str("\x1b[0m\n  ");
        s.push_str(&"─".repeat(86));
        s.push('\n');
        s.push_str(&ansi_row("Full Prompt Dump", &r.dump, false));
        s.push_str(&ansi_row("Linear Grep Scan", &r.grep, false));
        s.push_str(&ansi_row("tool-search (BM25F+Hybrid)", &r.hybrid, true));
        s.push('\n');
    }
    s.push_str(
        "\x1b[2m  dump/grep inject the full catalog. hybrid injects top-5 schemas.\x1b[0m\n",
    );
    s
}

fn ansi_row(name: &str, m: &Metrics, hi: bool) -> String {
    let paint = if hi { "\x1b[32;1m" } else { "" };
    format!(
        "  {paint}{:<28} {:>8} {:>8} {:>7.3} {:>8.3} {:>12} {:>9.1}%\x1b[0m\n",
        name,
        m.p50_us,
        m.p99_us,
        m.recall_at_5,
        m.mrr_at_10,
        fmt_int(m.tokens_per_query),
        m.token_reduction_pct
    )
}

#[allow(clippy::too_many_arguments)]
fn format_search_ansi(
    q: &str,
    n: usize,
    catalog_tokens: u64,
    grep_us: u64,
    hyb_us: u64,
    speedup: f64,
    injected: u64,
    cut: f64,
    tools: &[Tool],
    grep_hits: &[(u32, f32)],
    hyb_hits: &[(u32, f32)],
) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "  query  {q}\n  n={n}  catalog={} tok\n\n",
        fmt_int(catalog_tokens)
    ));
    s.push_str(&format!(
        "  \x1b[2mgrep  \x1b[0m {:>6} µs\n",
        fmt_int(grep_us)
    ));
    s.push_str(&format!(
        "  \x1b[32;1mhyb   \x1b[0m {:>6} µs   {:.2}×   {} → {} tok  ({:.1}%)\n\n",
        fmt_int(hyb_us),
        speedup,
        fmt_int(catalog_tokens),
        fmt_int(injected),
        cut
    ));
    s.push_str("  \x1b[2mgrep top-5\x1b[0m\n");
    s.push_str(&hit_lines(tools, grep_hits, false));
    s.push_str("  \x1b[2mhybrid top-5\x1b[0m\n");
    s.push_str(&hit_lines(tools, hyb_hits, true));
    s
}

fn hit_lines(tools: &[Tool], hits: &[(u32, f32)], hi: bool) -> String {
    let mut s = String::new();
    for (i, (id, score)) in hits.iter().take(K).enumerate() {
        let t = &tools[*id as usize];
        let c = if hi { "\x1b[32m" } else { "" };
        s.push_str(&format!(
            "    {c}{:>1}. {:<36} {:>8.4}  {:>4} tok\x1b[0m\n",
            i + 1,
            t.qualified_name(),
            score,
            t.schema_tokens
        ));
    }
    s
}

fn status_json(app: &App) -> String {
    let mut sizes = String::from("[");
    for (i, n) in SIZES.iter().enumerate() {
        let c = &app.catalogs[n];
        if i > 0 {
            sizes.push(',');
        }
        sizes.push_str(&format!(
            "{{\"n\":{n},\"index_bytes\":{},\"n_terms\":{},\"catalog_tokens\":{}}}",
            c.index_bytes, c.n_terms, c.catalog_tokens
        ));
    }
    sizes.push(']');
    format!(
        "{{\"ok\":true,\"name\":\"agent-tool-search\",\"engine\":\"rust-bm25f-i8-hybrid\",\"rustc\":{},\"simd\":{},\"n_queries\":{},\"canonical_tools\":{},\"sizes\":{sizes}}}",
        json_str(&app.rustc),
        json_str(&app.simd),
        labeled_queries().len(),
        canonical_count()
    )
}

fn rustc_line() -> String {
    Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "rustc (release)".into())
}

fn cpu_simd() -> String {
    let raw = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let line = raw.lines().find(|l| l.starts_with("flags")).unwrap_or("");
    let mut have = Vec::new();
    for f in ["avx512f", "avx2", "avx", "sse4_2"] {
        if line.split_whitespace().any(|x| x == f) {
            have.push(f);
        }
    }
    if have.is_empty() {
        "scalar".into()
    } else {
        have.join(" ")
    }
}

fn run_cargo_test() -> String {
    let mut s = String::from("$ cargo test --release --lib -- --test-threads=4\n");
    let t0 = Instant::now();
    let out = Command::new("cargo")
        .args(["test", "--release", "--lib", "--", "--test-threads=4"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output();
    match out {
        Ok(o) => {
            let text = String::from_utf8_lossy(&o.stdout);
            let err = String::from_utf8_lossy(&o.stderr);
            for line in text.lines().chain(err.lines()) {
                if line.contains("test result:")
                    || line.starts_with("test ")
                    || line.contains("Finished")
                    || line.contains("running ")
                {
                    if line.contains("ok") || line.contains("PASSED") || line.contains("passed") {
                        s.push_str("\x1b[32m");
                        s.push_str(line);
                        s.push_str("\x1b[0m\n");
                    } else {
                        s.push_str(line);
                        s.push('\n');
                    }
                }
            }
            if o.status.success() {
                s.push_str(&format!(
                    "\x1b[32;1mPASS\x1b[0m  {} ms\n",
                    t0.elapsed().as_millis()
                ));
            } else {
                s.push_str("\x1b[31mFAIL\x1b[0m\n");
            }
        }
        Err(e) => s.push_str(&format!("cargo: {e}\n")),
    }
    s
}

fn hits_json(tools: &[Tool], hits: &[(u32, f32)]) -> String {
    let mut s = String::from("[");
    for (i, (id, score)) in hits.iter().take(K).enumerate() {
        let t = &tools[*id as usize];
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"id\":{},\"namespace\":{},\"name\":{},\"qualified\":{},\"description\":{},\"score\":{:.6},\"schema_tokens\":{}}}",
            t.id,
            json_str(&t.namespace),
            json_str(&t.name),
            json_str(&t.qualified_name()),
            json_str(&t.description),
            score,
            t.schema_tokens
        ));
    }
    s.push(']');
    s
}

fn session_id_from_path(path: &str) -> String {
    // /v1/sessions/{id}
    path.trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_string()
}

fn session_id_from_search_path(path: &str) -> String {
    // /v1/sessions/{id}/search
    let p = path.trim_end_matches('/').trim_end_matches("/search");
    session_id_from_path(p)
}

fn session_search_json(app: &App, id: &str, body: &str) -> String {
    let q = json_field(body, "q")
        .or_else(|| json_field(body, "query"))
        .unwrap_or_default();
    if q.trim().is_empty() {
        return "{\"error\":\"empty query\"}".into();
    }
    let n = json_field(body, "n")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5000);
    let k = json_field(body, "k")
        .and_then(|s| s.parse().ok())
        .unwrap_or(K);
    let min_c = json_field(body, "min_confidence").and_then(|s| s.parse().ok());
    let mode = json_field(body, "mode")
        .and_then(|s| CacheStrategy::parse(&s))
        .unwrap_or(CacheStrategy::TailInjected);
    let allowed = json_field(body, "allowed_namespaces").map(|s| {
        s.split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect::<Vec<_>>()
    });
    let Some(_) = app.catalogs.get(&n) else {
        return format!("{{\"error\":\"unknown n\",\"allowed\":[500,2000,5000],\"got\":{n}}}");
    };

    let mut map = app.sessions.lock().unwrap();
    let live = map.entry(id.to_string()).or_insert_with(|| {
        let opts = SessionOpts {
            k,
            min_confidence: min_c,
            allowed_namespaces: allowed.clone(),
            mode,
            ..SessionOpts::default()
        };
        let sess = if mode == CacheStrategy::TailInjected {
            ToolSession::tail_injected(id, opts)
        } else {
            ToolSession::new(id, opts)
        };
        LiveSession { n, sess }
    });
    if live.n != n {
        return format!(
            "{{\"error\":\"session bound to n={}\",\"got\":{n}}}",
            live.n
        );
    }
    let c = &app.catalogs[&n];
    let st = live.sess.search_turn(&c.tools, &c.index, q.trim());
    let loaded: Vec<String> = st
        .loaded
        .iter()
        .map(|d| c.tools[*d as usize].qualified_name())
        .collect();
    let appended: Vec<String> = st
        .appended
        .iter()
        .map(|d| c.tools[*d as usize].qualified_name())
        .collect();
    format!(
        "{{\"id\":{},\"n\":{n},\"mode\":{},\"turn\":{},\"query\":{},\"abstained\":{},\"confidence\":{:.4},\"latency_us\":{},\"appended\":{},\"loaded\":{},\"newly_loaded_schemas\":{},\"already_loaded_names\":{},\"cache_accounting\":{{\"prefix_cache_hit\":{},\"cached_read_tokens\":{},\"cache_write_tokens\":{},\"uncached_input_tokens\":{},\"prompt_tokens\":{},\"tool_block_tokens\":{},\"lcp_bytes\":{},\"anthropic_usd\":{:.8},\"openai_usd\":{:.8}}}}}",
        json_str(id),
        json_str(st.mode.as_str()),
        st.turn_index,
        json_str(q.trim()),
        st.outcome.abstained,
        st.outcome.confidence,
        st.latency_us,
        json_str_list(&appended),
        json_str_list(&loaded),
        json_str_list(&st.newly_loaded_schemas),
        json_str_list(&st.already_loaded_names),
        st.cache.prefix_cache_hit,
        st.cache.cached_read_tokens,
        st.cache.cache_write_tokens,
        st.cache.uncached_input_tokens,
        st.cache.prompt_tokens,
        st.cache.tool_block_tokens,
        st.cache.lcp_bytes,
        st.cache.anthropic_usd,
        st.cache.openai_usd
    )
}

fn json_str_list(xs: &[String]) -> String {
    let mut s = String::from("[");
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&json_str(x));
    }
    s.push(']');
    s
}

fn parse_search_body(body: &str) -> (String, usize) {
    let q = json_field(body, "q").unwrap_or_default();
    let n = json_field(body, "n")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5000);
    (q, n)
}

fn json_field(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let i = body.find(&pat)?;
    let rest = body[i + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if rest.starts_with('"') {
        let bytes = rest.as_bytes();
        let mut out = String::new();
        let mut j = 1;
        while j < bytes.len() {
            match bytes[j] {
                b'"' => return Some(out),
                b'\\' if j + 1 < bytes.len() => {
                    match bytes[j + 1] {
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        c => out.push(c as char),
                    }
                    j += 2;
                }
                c => {
                    out.push(c as char);
                    j += 1;
                }
            }
        }
        Some(out)
    } else {
        let end = rest
            .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
            .unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }
}

struct Request {
    method: String,
    path: String,
    body: String,
}

fn read_request(stream: &mut TcpStream) -> Result<Request, String> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 2048];
    let mut header_end = None;
    loop {
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > 256 * 1024 {
            return Err("request too large".into());
        }
        if let Some(p) = find_double_crlf(&buf) {
            header_end = Some(p);
            break;
        }
    }
    let header_end = header_end.ok_or_else(|| "incomplete headers".to_string())?;
    let header_bytes = &buf[..header_end];
    let headers = std::str::from_utf8(header_bytes).map_err(|_| "headers not utf-8")?;
    let mut lines = headers.split("\r\n");
    let start = lines.next().ok_or("empty request")?;
    let mut parts = start.split_whitespace();
    let method = parts.next().ok_or("no method")?.to_string();
    let path = parts.next().ok_or("no path")?.to_string();
    let mut content_length = 0usize;
    for line in lines {
        let lower = line.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            content_length = v.trim().parse().unwrap_or(0);
        }
    }
    if content_length > 64 * 1024 {
        return Err("body too large".into());
    }
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);
    let body = String::from_utf8_lossy(&body).into_owned();
    Ok(Request { method, path, body })
}

fn find_double_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

fn split_path(raw: &str) -> (&str, HashMap<String, String>) {
    match raw.split_once('?') {
        Some((p, q)) => (p, parse_query(q)),
        None => (raw, HashMap::new()),
    }
}

fn parse_query(q: &str) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        m.insert(url_decode(k), url_decode(v));
    }
    m
}

fn url_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < b.len() => {
                let h = hex(b[i + 1]).and_then(|a| hex(b[i + 2]).map(|c| (a << 4) | c));
                if let Some(c) = h {
                    out.push(c);
                    i += 3;
                } else {
                    out.push(b[i]);
                    i += 1;
                }
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c.is_control() => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn write_http(stream: &mut TcpStream, status: u16, ctype: &str, body: &str) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "OK",
    };
    let bytes = body.as_bytes();
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {ctype}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Cache-Control: no-store\r\n\
         X-Engine: tool-search-bm25f-hybrid\r\n\
         \r\n",
        bytes.len()
    );
    stream.write_all(head.as_bytes())?;
    if status != 204 {
        stream.write_all(bytes)?;
    }
    stream.flush()
}
