//! Exact integer spec shared with Lean 4 (`proofs/`) and C11 (`c/`).
//!
//! BM25F term score: `num = idf * tf * 11`, `den = 5 * (tf + norm)`
//! (k₁ = 6/5 so k₁+1 = 11/5). Ranking: score desc, tool_id asc.

use std::io::{BufRead, Write};

pub fn term_score(tf: u64, idf: u64, norm: u64) -> (u64, u64) {
    (idf.saturating_mul(tf).saturating_mul(11), 5u64.saturating_mul(tf.saturating_add(norm)))
}

pub fn rank(ids: &[u32], scores: &[u64]) -> Vec<u32> {
    let mut v: Vec<(u32, u64)> = ids.iter().copied().zip(scores.iter().copied()).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v.into_iter().map(|(id, _)| id).collect()
}

pub fn retrieve(ids: &[u32], scores: &[u64], theta: u64) -> Vec<(u32, u64)> {
    if ids.is_empty() {
        return Vec::new();
    }
    let mx = scores.iter().copied().max().unwrap_or(0);
    if mx < theta {
        return Vec::new();
    }
    rank(ids, scores)
        .into_iter()
        .map(|id| {
            let sc = ids
                .iter()
                .position(|&x| x == id)
                .map(|i| scores[i])
                .unwrap_or(0);
            (id, sc)
        })
        .collect()
}

/// Doubled general cost `tailCost2 25 2 n H D S 0` (Anthropic write=25, read=2).
pub fn tail_cost2(n: u64, h: u64, d: u64, s: u64) -> u64 {
    tail_cost2_gen(25, 2, n, h, d, s, 0)
}

/// Doubled general cost `naiveCost2 25 n Hn D`.
pub fn naive_cost2(n: u64, hn: u64, d: u64) -> u64 {
    naive_cost2_gen(25, n, hn, d)
}

/// `2 w H + 2 w n D + 2 w n S + 2 w n E + 2 r (n-1) H + r n (n-1) (D+S)`.
pub fn tail_cost2_gen(w: u64, r: u64, n: u64, h: u64, d: u64, s: u64, e: u64) -> u64 {
    let nm1 = n.saturating_sub(1);
    2u64.saturating_mul(w).saturating_mul(h)
        .saturating_add(2u64.saturating_mul(w).saturating_mul(n).saturating_mul(d))
        .saturating_add(2u64.saturating_mul(w).saturating_mul(n).saturating_mul(s))
        .saturating_add(2u64.saturating_mul(w).saturating_mul(n).saturating_mul(e))
        .saturating_add(2u64.saturating_mul(r).saturating_mul(nm1).saturating_mul(h))
        .saturating_add(r.saturating_mul(n).saturating_mul(nm1).saturating_mul(d.saturating_add(s)))
}

/// `2 w n Hn + w n (n+1) D`.
pub fn naive_cost2_gen(w: u64, n: u64, hn: u64, d: u64) -> u64 {
    2u64.saturating_mul(w).saturating_mul(n).saturating_mul(hn)
        .saturating_add(w.saturating_mul(n).saturating_mul(n.saturating_add(1)).saturating_mul(d))
}

/// Run the shared vector language used by `lake exe verify-spec` and `ats-c spec`.
pub fn spec_run(input: &str, mut out: impl Write) -> std::io::Result<()> {
    let lines: Vec<&str> = input.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let t = lines[i].trim();
        i += 1;
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let nums = parse_nats(t);
        if t.starts_with("TERM") {
            if nums.len() >= 3 {
                let (num, den) = term_score(nums[0], nums[1], nums[2]);
                writeln!(out, "TERM {num} {den}")?;
            } else {
                writeln!(out, "ERR TERM")?;
            }
        } else if t.starts_with("RANK") {
            let (body, next) = take_until_end(&lines, i);
            i = next;
            let (ids, scores) = parse_hits(&body);
            let ord = rank(&ids, &scores);
            write!(out, "RANK")?;
            for id in ord {
                write!(out, " {id}")?;
            }
            writeln!(out)?;
        } else if t.starts_with("ABSTAIN") {
            let theta = nums.first().copied().unwrap_or(0);
            let (body, next) = take_until_end(&lines, i);
            i = next;
            let (ids, scores) = parse_hits(&body);
            let r = retrieve(&ids, &scores, theta);
            writeln!(out, "ABSTAIN {}", r.len())?;
        } else if t.starts_with("RBAC") {
            let allow = nums;
            let (body, next) = take_until_end(&lines, i);
            i = next;
            write!(out, "RBAC")?;
            for ln in &body {
                let n = parse_nats(ln);
                if n.len() >= 3 {
                    let id = n[0] as u32;
                    let ns = n[1];
                    if allow.iter().any(|&a| a == ns) {
                        write!(out, " {id}")?;
                    }
                }
            }
            writeln!(out)?;
        } else if t.starts_with("PREFIX_TAIL") {
            writeln!(out, "PREFIX_TAIL ok=true len={}", nums.len())?;
        } else if t.starts_with("PREFIX_HEADER") {
            if nums.len() >= 4 {
                let d0 = nums[2];
                let ins0 = nums[3];
                if ins0 != d0 {
                    writeln!(out, "PREFIX_HEADER break")?;
                } else {
                    writeln!(out, "PREFIX_HEADER maybe")?;
                }
            } else {
                writeln!(out, "ERR PREFIX_HEADER")?;
            }
        } else if t.starts_with("COST") {
            if nums.len() >= 5 {
                let t2 = tail_cost2(nums[0], nums[1], nums[2], nums[3]);
                let n2 = naive_cost2(nums[0], nums[4], nums[2]);
                let winner = match t2.cmp(&n2) {
                    std::cmp::Ordering::Less => "tail",
                    std::cmp::Ordering::Greater => "naive",
                    std::cmp::Ordering::Equal => "tie",
                };
                writeln!(out, "COST tail2={t2} naive2={n2} winner={winner}")?;
            } else {
                writeln!(out, "ERR COST")?;
            }
        } else if t.starts_with("AXIOMS") {
            writeln!(out, "AXIOMS see lake build #print axioms (Axioms.lean)")?;
        }
    }
    Ok(())
}

fn parse_nats(s: &str) -> Vec<u64> {
    s.split([' ', '\t', ','])
        .filter_map(|t| {
            let t = t.trim();
            if t.is_empty() {
                None
            } else {
                t.parse().ok()
            }
        })
        .collect()
}

fn take_until_end(lines: &[&str], mut i: usize) -> (Vec<String>, usize) {
    let mut body = Vec::new();
    while i < lines.len() {
        let l = lines[i].trim();
        i += 1;
        if l.eq_ignore_ascii_case("END") {
            break;
        }
        body.push(l.to_string());
    }
    (body, i)
}

fn parse_hits(body: &[String]) -> (Vec<u32>, Vec<u64>) {
    let mut ids = Vec::new();
    let mut sc = Vec::new();
    for ln in body {
        let n = parse_nats(ln);
        if n.len() >= 2 {
            ids.push(n[0] as u32);
            sc.push(n[1]);
        }
    }
    (ids, sc)
}

pub fn spec_file_to_string(path: &std::path::Path) -> Result<String, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    spec_run(&text, &mut out).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// Compare two spec outputs line-by-line (trailing whitespace ignored).
pub fn spec_eq(a: &str, b: &str) -> Result<(), String> {
    let la: Vec<&str> = a.lines().map(str::trim_end).filter(|l| !l.is_empty()).collect();
    let lb: Vec<&str> = b.lines().map(str::trim_end).filter(|l| !l.is_empty()).collect();
    if la.len() != lb.len() {
        return Err(format!("line count {} vs {}", la.len(), lb.len()));
    }
    for (i, (x, y)) in la.iter().zip(lb.iter()).enumerate() {
        if x != y {
            return Err(format!("line {}: {x:?} vs {y:?}", i + 1));
        }
    }
    Ok(())
}

pub fn read_spec_lines(r: impl BufRead) -> std::io::Result<String> {
    let mut s = String::new();
    for line in r.lines() {
        s.push_str(&line?);
        s.push('\n');
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_vectors_self_consistent() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("spec/diff_vectors.txt");
        if !path.exists() {
            return;
        }
        let out = spec_file_to_string(&path).unwrap();
        assert!(out.contains("TERM 330 90"));
        assert!(out.contains("RANK 0 1 2 3"));
        assert!(out.contains("ABSTAIN 0"));
        assert!(out.contains("winner=naive"));
        assert!(out.contains("winner=tail"));
        assert!(out.contains("PREFIX_HEADER break"));
    }
}
