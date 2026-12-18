//! CLI: `tool-search bench` and `tool-search search`.

use std::env;
use std::io::{self, Write};
use std::process::Command;
use std::time::Instant;

use tool_search::dataset::{canonical_count, generate_catalog, labeled_queries};
use tool_search::eval::{eval_dump, eval_grep, eval_hybrid, sample_queries, Metrics};
use tool_search::hybrid::HybridIndex;

fn main() {
    let mut args = env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "bench".into());
    match cmd.as_str() {
        "search" => cmd_search(args),
        "bench" => cmd_bench(args),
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
         Usage:\n  tool-search bench [--sizes 500,2000,5000] [--warmup N] [--iters N]\n  \
         tool-search search --n 2000 --k 5 --query \"refund a duplicate card charge\"\n  \
         tool-search hardware\n"
    );
}

fn cmd_search(mut args: impl Iterator<Item = String>) {
    let mut n = 2000usize;
    let mut k = 5usize;
    let mut query = String::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--n" => n = args.next().unwrap().parse().unwrap(),
            "--k" => k = args.next().unwrap().parse().unwrap(),
            "--query" => query = args.next().unwrap_or_default(),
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
    let t0 = Instant::now();
    let hits = idx.search(&query, k);
    let us = t0.elapsed().as_micros();
    println!("query: {query}");
    println!(
        "catalog: {n}  latency: {us} µs  index: {}",
        fmt_bytes(idx.memory_bytes())
    );
    for (i, (d, s)) in hits.iter().enumerate() {
        let t = &tools[*d as usize];
        println!(
            "  {:>2}.  {:<32}  {:>8.4}  {} tokens",
            i + 1,
            t.qualified_name(),
            s,
            t.schema_tokens
        );
        println!("      {}", t.description);
    }
}

fn parse_sizes(
    args: &mut impl Iterator<Item = String>,
    warmup: &mut u32,
    iters: &mut u32,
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
    let sizes = parse_sizes(&mut args, &mut warmup, &mut iters);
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
        run_size(&mut w, *n, warmup, iters, samples);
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

fn run_size(w: &mut impl Write, n: usize, warmup: u32, iters: u32, samples: bool) {
    let tools = generate_catalog(n);
    let t_build = Instant::now();
    let index = HybridIndex::build(&tools);
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    let dump = eval_dump(&tools, warmup.min(2), iters.max(5));
    let grep = eval_grep(&tools, warmup.min(2), iters.max(5).min(8));
    let hyb = eval_hybrid(&tools, &index, warmup, iters);

    let _ = writeln!(
        w,
        "  \x1b[1mN = {n} tools\x1b[0m  ·  index build {build_ms:.1} ms  ·  index {}  ·  BM25 terms {}",
        fmt_bytes(index.memory_bytes()),
        index.bm25().n_terms()
    );
    let _ = writeln!(w);
    print_table(w, &dump, &grep, &hyb);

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

fn print_table(w: &mut impl Write, dump: &Metrics, grep: &Metrics, hyb: &Metrics) {
    let hdr = format!(
        "  {:<28} {:>8} {:>8} {:>7} {:>8} {:>12} {:>10}",
        "method", "p50 µs", "p99 µs", "R@5", "MRR@10", "tokens/q", "cut %"
    );
    let _ = writeln!(w, "\x1b[2m{hdr}\x1b[0m");
    let _ = writeln!(w, "  {}", "─".repeat(86));
    row(w, "Full Prompt Dump", dump, false);
    row(w, "Linear Grep Scan", grep, false);
    row(w, "tool-search (BM25F+Hybrid)", hyb, true);
}

fn row(w: &mut impl Write, name: &str, m: &Metrics, hi: bool) {
    let paint = if hi { "\x1b[32;1m" } else { "\x1b[0m" };
    let _ = writeln!(
        w,
        "  {paint}{:<28} {:>8} {:>8} {:>7.3} {:>8.3} {:>12} {:>9.1}%\x1b[0m",
        name,
        m.p50_us,
        m.p99_us,
        m.recall_at_5,
        m.mrr_at_10,
        fmt_int(m.tokens_per_query),
        m.token_reduction_pct
    );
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
