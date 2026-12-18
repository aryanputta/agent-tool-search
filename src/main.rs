//! CLI: `tool-search bench` and `tool-search search`.

use std::env;
use std::io::{self, Write};
use std::process::Command;
use std::time::Instant;

use tool_search::baselines::{catalog_prompt_tokens, grep_search, serialize_corpus};
use tool_search::dataset::{canonical_count, generate_catalog, labeled_queries};
use tool_search::eval::{
    concurrent_qps, eval_bm25, eval_dump, eval_grep, eval_hybrid, eval_ranked, resolve_qrels,
    sample_queries, Metrics,
};
use tool_search::hybrid::{HybridIndex, SearchOpts};
use tool_search::jsonl::{load_queries_jsonl, load_tools_jsonl};

fn main() {
    let mut args = env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "bench".into());
    match cmd.as_str() {
        "search" => cmd_search(args),
        "bench" => cmd_bench(args),
        "eval-dataset" => cmd_eval_dataset(args),
        "hardware" => print_hardware(),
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
        "tool-search — lazy-load MCP tool schemas via inverted-index search\n\n\
         Usage:\n  tool-search bench [--sizes 500,2000,5000] [--warmup N] [--iters N] [--threads N]\n  \
         tool-search search --n 2000 --k 5 [--min-confidence 0.34] --query \"...\"\n  \
         tool-search eval-dataset --corpus tools.jsonl --queries q.jsonl [--threads 4] [--grep-max-queries N]\n  \
         tool-search hardware\n"
    );
}

fn cmd_search(mut args: impl Iterator<Item = String>) {
    let mut n = 2000usize;
    let mut k = 5usize;
    let mut query = String::new();
    let mut min_conf: Option<f32> = None;
    let mut allowed: Option<Vec<String>> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--n" => n = args.next().unwrap().parse().unwrap(),
            "--k" => k = args.next().unwrap().parse().unwrap(),
            "--query" => query = args.next().unwrap_or_default(),
            "--min-confidence" => min_conf = args.next().and_then(|x| x.parse().ok()),
            "--allowed-namespaces" => {
                if let Some(v) = args.next() {
                    allowed = Some(
                        v.split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect(),
                    );
                }
            }
            _ => {
                if query.is_empty() {
                    query = a;
                }
            }
        }
    }
    if query.is_empty() {
        eprintln!("missing --query");
        std::process::exit(2);
    }
    let tools = generate_catalog(n);
    let idx = HybridIndex::build(&tools);
    let allowed_ref = allowed.as_deref();
    let t0 = Instant::now();
    let out = idx.search_ex(
        &query,
        SearchOpts {
            k,
            min_confidence: min_conf,
            allowed_namespaces: allowed_ref,
            ..SearchOpts::default()
        },
    );
    let us = t0.elapsed().as_micros();
    println!("query: {query}");
    println!(
        "catalog: {n}  latency: {us} µs  index: {}  confidence: {:.3}  coverage: {:.3}  abstained: {}",
        fmt_bytes(idx.memory_bytes()),
        out.confidence,
        out.coverage,
        out.abstained
    );
    if out.abstained {
        println!("  (no in-catalog tool matched with calibrated confidence)");
    }
    for (i, h) in out.hits.iter().enumerate() {
        let t = &tools[h.doc as usize];
        println!(
            "  {:>2}.  {:<32}  {:>8.4}  {} tokens",
            i + 1,
            t.qualified_name(),
            h.score,
            t.schema_tokens
        );
        println!("      {}", t.description);
    }
}

fn parse_sizes(
    args: &mut impl Iterator<Item = String>,
    warmup: &mut u32,
    iters: &mut u32,
    threads: &mut usize,
) -> Vec<usize> {
    let mut sizes = vec![500usize, 2000, 5000];
    while let Some(a) = args.next() {
        match a.as_str() {
            "--sizes" => {
                if let Some(v) = args.next() {
                    sizes = v.split(',').filter_map(|x| x.parse().ok()).collect();
                }
            }
            "--warmup" => *warmup = args.next().and_then(|x| x.parse().ok()).unwrap_or(*warmup),
            "--iters" => *iters = args.next().and_then(|x| x.parse().ok()).unwrap_or(*iters),
            "--threads" => *threads = args.next().and_then(|x| x.parse().ok()).unwrap_or(*threads),
            "--quick" => {
                *warmup = 1;
                *iters = 3;
                sizes = vec![500];
            }
            _ => {}
        }
    }
    sizes
}

fn cmd_bench(mut args: impl Iterator<Item = String>) {
    let mut warmup = 8u32;
    let mut iters = 25u32;
    let mut threads = 1usize;
    let sizes = parse_sizes(&mut args, &mut warmup, &mut iters, &mut threads);
    let out = io::stdout();
    let mut w = io::BufWriter::new(out.lock());

    banner(&mut w);
    let _ = writeln!(w);
    print_hardware_to(&mut w);
    let _ = writeln!(w);
    print_test_gate(&mut w);
    let _ = writeln!(w);

    let nq = labeled_queries().len();
    let _ = writeln!(
        w,
        "  eval suite: {nq} labeled queries  ·  canonical tools: {}  ·  warmup {warmup}  iters {iters}/query",
        canonical_count()
    );
    let _ = writeln!(w);

    for (i, n) in sizes.iter().enumerate() {
        if i > 0 {
            let _ = writeln!(w);
        }
        let samples = *n == 2000 || (i + 1 == sizes.len() && !sizes.contains(&2000));
        run_size(&mut w, *n, warmup, iters, samples, threads);
    }

    let _ = writeln!(w);
    let _ = writeln!(
        w,
        "  notes: dump/grep inject the full catalog (Recall trivially 1.0 for dump)."
    );
    let _ = writeln!(
        w,
        "         tool-search injects the top-5 schemas/query. Latency is CPU search only."
    );
    let _ = w.flush();
}

fn run_size(w: &mut impl Write, n: usize, warmup: u32, iters: u32, samples: bool, threads: usize) {
    let tools = generate_catalog(n);
    let t_build = Instant::now();
    let index = HybridIndex::build(&tools);
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    let dump = eval_dump(&tools, warmup.min(2), iters.max(5));
    let grep = eval_grep(&tools, warmup.min(2), iters.max(5).min(8));
    let bm = eval_bm25(&tools, &index, warmup, iters);
    let hyb = eval_hybrid(&tools, &index, warmup, iters);

    let _ = writeln!(
        w,
        "  \x1b[1mN = {n} tools\x1b[0m  ·  index build {build_ms:.1} ms  ·  index {}  ·  BM25 terms {}",
        fmt_bytes(index.memory_bytes()),
        index.bm25().n_terms()
    );
    let _ = writeln!(w);
    print_table(w, &dump, &grep, &bm, &hyb);
    if threads > 1 {
        let qs: Vec<&str> = labeled_queries().iter().map(|q| q.text).collect();
        let (qps, p50, p99) = concurrent_qps(&index, &qs, threads, 4);
        let _ = writeln!(
            w,
            "  concurrent  threads={threads}  QPS={qps:.0}  p50={p50} µs  p99={p99} µs"
        );
    }

    if samples {
        let _ = writeln!(w);
        let _ = writeln!(w, "  \x1b[1msample queries\x1b[0m (top-3, live)");
        for s in sample_queries(&tools, &index) {
            let _ = writeln!(
                w,
                "    \x1b[36m« {} »\x1b[0m   {:>5} µs",
                s.query, s.latency_us
            );
            for (i, (name, score)) in s.tools.iter().enumerate() {
                let _ = writeln!(w, "        {}.  {:<34}  {:>7.4}", i + 1, name, score);
            }
        }
    }
}

fn print_table(
    w: &mut impl Write,
    dump: &Metrics,
    grep: &Metrics,
    bm: &Metrics,
    hyb: &Metrics,
) {
    let hdr = format!(
        "  {:<28} {:>8} {:>8} {:>7} {:>8} {:>8} {:>8} {:>12} {:>8}",
        "method", "p50 µs", "p99 µs", "R@5", "R@10", "NDCG@10", "MRR@10", "tokens/q", "cut %"
    );
    let _ = writeln!(w, "\x1b[2m{hdr}\x1b[0m");
    let _ = writeln!(w, "  {}", "─".repeat(108));
    row(w, "Full Prompt Dump", dump, false);
    row(w, "Linear Grep Scan", grep, false);
    row(w, "BM25-only", bm, false);
    row(w, "tool-search (BM25F+Hybrid)", hyb, true);
}

fn row(w: &mut impl Write, name: &str, m: &Metrics, hi: bool) {
    let paint = if hi { "\x1b[32;1m" } else { "\x1b[0m" };
    let _ = writeln!(
        w,
        "  {paint}{:<28} {:>8} {:>8} {:>7.3} {:>8.3} {:>8.3} {:>8.3} {:>12} {:>7.1}%\x1b[0m",
        name,
        m.p50_us,
        m.p99_us,
        m.recall_at_5,
        m.recall_at_10,
        m.ndcg_at_10,
        m.mrr_at_10,
        fmt_int(m.tokens_per_query),
        m.token_reduction_pct
    );
}

fn cmd_eval_dataset(mut args: impl Iterator<Item = String>) {
    use std::path::PathBuf;
    let mut corpus = PathBuf::new();
    let mut queries = PathBuf::new();
    let mut warmup = 1u32;
    let mut iters = 1u32;
    let mut threads = 4usize;
    let mut skip_grep = false;
    let mut max_q: Option<usize> = None;
    let mut grep_max: Option<usize> = None;
    let mut examples = 5usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--corpus" => corpus = PathBuf::from(args.next().unwrap_or_default()),
            "--queries" => queries = PathBuf::from(args.next().unwrap_or_default()),
            "--warmup" => warmup = args.next().and_then(|x| x.parse().ok()).unwrap_or(warmup),
            "--iters" => iters = args.next().and_then(|x| x.parse().ok()).unwrap_or(iters),
            "--threads" => threads = args.next().and_then(|x| x.parse().ok()).unwrap_or(threads),
            "--skip-grep" => skip_grep = true,
            "--grep-max-queries" => grep_max = args.next().and_then(|x| x.parse().ok()),
            "--max-queries" => max_q = args.next().and_then(|x| x.parse().ok()),
            "--examples" => examples = args.next().and_then(|x| x.parse().ok()).unwrap_or(examples),
            other => {
                eprintln!("unknown flag {other}");
                std::process::exit(2);
            }
        }
    }
    if corpus.as_os_str().is_empty() || queries.as_os_str().is_empty() {
        eprintln!("eval-dataset requires --corpus <jsonl> --queries <jsonl>");
        std::process::exit(2);
    }
    let tools = load_tools_jsonl(&corpus).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let raw_q = load_queries_jsonl(&queries).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let mut pairs: Vec<(String, Vec<String>)> = raw_q
        .into_iter()
        .map(|q| (q.text, q.relevant))
        .collect();
    if let Some(m) = max_q {
        pairs.truncate(m);
    }
    let qrels = resolve_qrels(&tools, &pairs);
    eprintln!(
        "  loaded {} tools, {} queries ({} with resolved labels)",
        tools.len(),
        pairs.len(),
        qrels.len()
    );
    let t_build = Instant::now();
    let index = HybridIndex::build(&tools);
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;
    let catalog_tokens = catalog_prompt_tokens(&tools);
    eprintln!(
        "  index build {build_ms:.1} ms  ·  {}  ·  {} terms",
        fmt_bytes(index.memory_bytes()),
        index.bm25().n_terms()
    );

    let dump = eval_dump(&tools, warmup.min(1), iters.max(3).min(8));
    let mut grep = if skip_grep {
        Metrics {
            n_docs: tools.len(),
            n_queries: qrels.len(),
            recall_at_5: 0.0,
            recall_at_10: 0.0,
            mrr_at_10: 0.0,
            ndcg_at_10: 0.0,
            completeness_at_10: 0.0,
            p50_us: 0,
            p99_us: 0,
            tokens_per_query: catalog_tokens,
            catalog_tokens,
            token_reduction_pct: 0.0,
            index_bytes: 0,
            qps: 0.0,
        }
    } else {
        let corpus_s = serialize_corpus(&tools);
        let grep_q: Vec<(String, Vec<u32>)> = match grep_max {
            Some(n) => qrels.iter().take(n).cloned().collect(),
            None => qrels.clone(),
        };
        eprintln!(
            "  grep subset: {} / {} queries",
            grep_q.len(),
            qrels.len()
        );
        eval_ranked(
            &tools,
            &grep_q,
            |q, k| grep_search(&corpus_s, q, k),
            5,
            catalog_tokens,
            corpus_s.iter().map(|s| s.len()).sum(),
            0,
            1,
        )
    };
    // Grep still injects the full catalog into the prompt (scan ≠ retrieve).
    grep.tokens_per_query = catalog_tokens;
    grep.token_reduction_pct = 0.0;
    let bm = eval_ranked(
        &tools,
        &qrels,
        |q, k| index.bm25().search(q, k),
        5,
        catalog_tokens,
        index.bm25().memory_bytes(),
        warmup,
        iters,
    );
    let hyb = eval_ranked(
        &tools,
        &qrels,
        |q, k| index.search(q, k),
        5,
        catalog_tokens,
        index.memory_bytes(),
        warmup,
        iters,
    );
    let qs: Vec<&str> = qrels.iter().take(256).map(|(q, _)| q.as_str()).collect();
    let (qps, cq_p50, cq_p99) = concurrent_qps(&index, &qs, threads.max(1), 2);

    let out = io::stdout();
    let mut w = io::BufWriter::new(out.lock());
    let _ = writeln!(
        w,
        "  dataset  tools={}  queries={}  build={build_ms:.1} ms  index={}  threads={threads}  QPS={qps:.0}  conc p50/p99={cq_p50}/{cq_p99} µs",
        tools.len(),
        qrels.len(),
        fmt_bytes(index.memory_bytes())
    );
    let _ = writeln!(
        w,
        "  C@10 hybrid={:.3}  grep={:.3}  bm25={:.3}",
        hyb.completeness_at_10, grep.completeness_at_10, bm.completeness_at_10
    );
    print_table(&mut w, &dump, &grep, &bm, &hyb);

    let _ = writeln!(w);
    let _ = writeln!(w, "  \x1b[1mexample queries\x1b[0m (hybrid vs grep vs bm25)");
    let mut shown = 0usize;
    let corpus_s = if skip_grep {
        Vec::new()
    } else {
        serialize_corpus(&tools)
    };
    for (q, rel) in &qrels {
        if shown >= examples {
            break;
        }
        let h = index.search(q, 5);
        let g = if skip_grep {
            Vec::new()
        } else {
            grep_search(&corpus_s, q, 5)
        };
        let b = index.bm25().search(q, 5);
        let h1 = h.first().map(|x| tools[x.0 as usize].key.as_str()).unwrap_or("-");
        let g1 = g.first().map(|x| tools[x.0 as usize].key.as_str()).unwrap_or("-");
        let b1 = b.first().map(|x| tools[x.0 as usize].key.as_str()).unwrap_or("-");
        let gold = rel
            .iter()
            .map(|id| tools[*id as usize].key.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let hybrid_hit = h.iter().any(|(d, _)| rel.contains(d));
        let grep_hit = g.iter().any(|(d, _)| rel.contains(d));
        if hybrid_hit && !grep_hit {
            let _ = writeln!(
                w,
                "    « {} »\n      gold={gold}\n      hybrid={h1}  grep={g1}  bm25={b1}",
                if q.len() > 96 { &q[..96] } else { q }
            );
            shown += 1;
        }
    }
    if shown < examples {
        for (q, rel) in qrels.iter().take(examples) {
            let h = index.search(q, 3);
            let names: Vec<_> = h
                .iter()
                .map(|(d, _)| tools[*d as usize].key.as_str())
                .collect();
            let gold = rel
                .iter()
                .map(|id| tools[*id as usize].key.as_str())
                .collect::<Vec<_>>()
                .join(",");
            let _ = writeln!(
                w,
                "    « {} »  gold={gold}  hybrid={names:?}",
                if q.len() > 96 { &q[..96] } else { q }
            );
        }
    }
    let _ = w.flush();
}

fn banner(w: &mut impl Write) {
    let _ = writeln!(w);
    let _ = writeln!(
        w,
        "  \x1b[1mtool-search\x1b[0m  ·  inverted index for lazy-loading agent tools"
    );
    let _ = writeln!(
        w,
        "  \x1b[2mBM25F + Block-Max WAND  →  char-trigram  →  int8 hashed-vector RRF\x1b[0m"
    );
}

fn print_hardware() {
    print_hardware_to(&mut io::stdout());
}

fn print_hardware_to(w: &mut impl Write) {
    let cpu = first_line(
        "sh",
        &["-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"],
    )
    .or_else(|| first_line("uname", &["-p"]))
    .unwrap_or_else(|| "unknown CPU".into());
    let cores = first_line("nproc", &[]).unwrap_or_else(|| "?".into());
    let rustc = first_line("rustc", &["--version"]).unwrap_or_default();
    let flags = cpu_flags();
    let _ = writeln!(w, "  \x1b[1mhardware\x1b[0m");
    let _ = writeln!(w, "    cpu     {}", cpu.trim());
    let _ = writeln!(w, "    cores   {}", cores.trim());
    let _ = writeln!(w, "    rustc   {}", rustc.trim());
    let _ = writeln!(w, "    simd    {flags}");
}

fn cpu_flags() -> String {
    let raw = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let line = raw.lines().find(|l| l.starts_with("flags")).unwrap_or("");
    let mut have = Vec::new();
    for f in ["avx512f", "avx512vnni", "avx2", "avx", "sse4_2"] {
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

fn print_test_gate(w: &mut impl Write) {
    let _ = writeln!(w, "  \x1b[1mparity gate\x1b[0m  cargo test --release --lib");
    let t0 = Instant::now();
    let out = Command::new("cargo")
        .args(["test", "--release", "--lib", "--", "--test-threads=4"])
        .output();
    match out {
        Ok(o) => {
            let ms = t0.elapsed().as_millis();
            let text = String::from_utf8_lossy(&o.stdout);
            let summary = text
                .lines()
                .rev()
                .find(|l| l.contains("test result:"))
                .unwrap_or("test result: (see logs)");
            if o.status.success() {
                let _ = writeln!(w, "    \x1b[32m{summary}\x1b[0m  ({ms} ms)");
            } else {
                let _ = writeln!(w, "    \x1b[31m{summary}\x1b[0m");
                let _ = writeln!(w, "{}", String::from_utf8_lossy(&o.stderr));
            }
        }
        Err(e) => {
            let _ = writeln!(w, "    cargo test skipped: {e}");
        }
    }
}

fn first_line(cmd: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(cmd).args(args).output().ok()?;
    if !o.status.success() {
        return None;
    }
    String::from_utf8(o.stdout)
        .ok()
        .map(|s| s.lines().next().unwrap_or("").to_string())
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
