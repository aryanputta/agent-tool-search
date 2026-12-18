//! Query/document tokenizer: identifier splitting, stopwords, light stemming,
//! and a small abbreviation expander for agent shorthand (`tx`, `acct`, `pr`).

const STOP: &[&str] = &[
    "a", "an", "the", "to", "of", "for", "and", "or", "in", "on", "with", "by", "from", "is",
    "are", "be", "this", "that", "it", "as", "at", "into", "via", "use", "using", "used", "please",
    "can", "could", "would", "should", "i", "we", "me", "my", "our", "you", "your", "do", "does",
    "how", "what", "when", "where", "who", "which", "their", "them", "then", "than", "if", "so",
    "not", "no", "yes", "just", "also", "new", "get", "set",
];

/// Agent shorthand that must not be dropped as noise.
const ABBREV: &[(&str, &[&str])] = &[
    ("tx", &["transaction", "payment", "transfer"]),
    ("txn", &["transaction"]),
    ("inv", &["invoice"]),
    ("acct", &["account"]),
    ("auth", &["authorize", "authentication", "oauth"]),
    ("pr", &["pull", "request"]),
    ("prs", &["pull", "request"]),
    ("k8s", &["kubernetes"]),
    ("kube", &["kubernetes"]),
    ("gh", &["github"]),
    ("s3", &["s3", "bucket", "object"]),
    ("ec2", &["ec2", "instance"]),
    ("iam", &["iam", "role", "identity"]),
    ("sql", &["sql", "query"]),
    ("db", &["database"]),
    ("crm", &["crm", "salesforce"]),
    ("pm", &["payment", "method"]),
    ("cc", &["card", "credit"]),
    ("refund", &["refund"]),
];

#[inline]
fn is_stop(tok: &str) -> bool {
    STOP.iter().any(|s| *s == tok)
}

/// Split `createPaymentIntent` / `create_payment_intent` / `create-payment.intent`.
/// Digit runs stay glued (`s3`, `k8s`, `m6i`) so cloud identifiers survive.
pub fn split_ident(s: &str, out: &mut Vec<String>) {
    let chars: Vec<char> = s.chars().collect();
    let mut buf = String::new();
    for i in 0..chars.len() {
        let c = chars[i];
        if !c.is_ascii_alphanumeric() {
            flush_ident(&mut buf, out);
            continue;
        }
        if c.is_ascii_uppercase() && !buf.is_empty() {
            let prev = chars[i - 1];
            let next_lower = i + 1 < chars.len() && chars[i + 1].is_ascii_lowercase();
            if prev.is_ascii_lowercase()
                || prev.is_ascii_digit()
                || (prev.is_ascii_uppercase() && next_lower)
            {
                flush_ident(&mut buf, out);
            }
        }
        buf.push(c.to_ascii_lowercase());
    }
    flush_ident(&mut buf, out);
}

fn flush_ident(buf: &mut String, out: &mut Vec<String>) {
    if buf.is_empty() {
        return;
    }
    let t = std::mem::take(buf);
    if t.len() == 1 && t.chars().all(|c| c.is_ascii_digit()) {
        return;
    }
    out.push(t);
}

/// Very small suffix stemmer; skips tokens shorter than 4 to avoid wrecking `auth`.
pub fn stem(tok: &str) -> String {
    let b = tok.as_bytes();
    let n = b.len();
    if n < 4 {
        return tok.to_string();
    }
    let ends = |suf: &[u8]| n >= suf.len() && &b[n - suf.len()..] == suf;

    if ends(b"ational") && n > 9 {
        return format!("{}ate", &tok[..n - 7]);
    }
    if ends(b"ization") && n > 9 {
        return format!("{}ize", &tok[..n - 7]);
    }
    if ends(b"ation") && n > 7 {
        return format!("{}ate", &tok[..n - 3]);
    }
    if ends(b"ness") && n > 8 {
        return tok[..n - 4].to_string();
    }
    if ends(b"ing") && n > 5 {
        let stem = &tok[..n - 3];
        if stem.len() >= 3 {
            return stem.to_string();
        }
    }
    if ends(b"ies") && n > 4 {
        return format!("{}y", &tok[..n - 3]);
    }
    if ends(b"es") && n > 4 && matches!(b[n - 3], b's' | b'x' | b'z' | b'h') {
        return tok[..n - 2].to_string();
    }
    if ends(b"ed") && n > 5 {
        return tok[..n - 2].to_string();
    }
    if ends(b"s") && n > 4 && b[n - 2] != b's' {
        return tok[..n - 1].to_string();
    }
    tok.to_string()
}

pub fn tokenize(text: &str) -> Vec<String> {
    tokenize_ex(text, false)
}

/// Query tokenizer: identifier split + stem + abbreviation expansion.
pub fn tokenize_query(text: &str) -> Vec<String> {
    tokenize_ex(text, true)
}

fn tokenize_ex(text: &str, expand: bool) -> Vec<String> {
    let mut raw = Vec::new();
    split_ident(text, &mut raw);
    let mut out = Vec::with_capacity(raw.len() + 4);
    for t in raw {
        if t.len() < 2 && t != "s3" {
            continue;
        }
        if is_stop(&t) {
            continue;
        }
        if expand {
            if let Some((_, exp)) = ABBREV.iter().find(|(k, _)| *k == t) {
                for e in *exp {
                    let s = stem(e);
                    push_unique(&mut out, s);
                }
                continue;
            }
        }
        let s = stem(&t);
        if is_stop(&s) {
            continue;
        }
        // Consonant skeleton so typos that drop vowels (`refnd`/`chrg`)
        // collide with `refund`/`charge` as the same term. Not query-specific.
        if s.len() >= 4 {
            let folded = fold_consonants(&s);
            if folded.len() >= 3 && folded != s {
                push_unique(&mut out, folded);
            }
        } else if expand && s.len() >= 3 {
            let folded = fold_consonants(&s);
            if folded.len() >= 3 {
                push_unique(&mut out, folded);
            }
        }
        push_unique(&mut out, s);
    }
    out
}

fn push_unique(out: &mut Vec<String>, s: String) {
    if !out.iter().any(|x| x == &s) {
        out.push(s);
    }
}

/// Drop ASCII vowels so `refnd` and `refund` share a term.
pub fn fold_consonants(tok: &str) -> String {
    tok.chars()
        .filter(|c| !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u'))
        .collect()
}

/// Identifier tokens from a query *before* stemming / abbrev expand.
/// Used for token-level trigram matching so typos like `refnd` / `chrg` still
/// align with `refund` / `charge` instead of being fused into one blob.
pub fn raw_query_tokens(text: &str) -> Vec<String> {
    let mut raw = Vec::new();
    split_ident(text, &mut raw);
    raw.into_iter()
        .filter(|t| t.len() >= 2 && !is_stop(t))
        .collect()
}

/// Character trigrams over the lowercase alphanumerics of `text`, padded.
pub fn char_trigrams(text: &str) -> Vec<u32> {
    let mut chars: Vec<char> = Vec::with_capacity(text.len() + 2);
    chars.push('$');
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            chars.push(c.to_ascii_lowercase());
        } else if !chars.last().copied().unwrap_or('$').eq(&'_') && chars.len() > 1 {
            chars.push('_');
        }
    }
    chars.push('$');
    if chars.len() < 3 {
        return Vec::new();
    }
    let mut grams = Vec::with_capacity(chars.len());
    for w in chars.windows(3) {
        grams.push(trigram_hash(w[0], w[1], w[2]));
    }
    grams.sort_unstable();
    grams.dedup();
    grams
}

#[inline]
pub fn trigram_hash(a: char, b: char, c: char) -> u32 {
    // 6 bits per char is enough for ascii identifiers.
    ((a as u32) & 0x7f) << 14 | ((b as u32) & 0x7f) << 7 | ((c as u32) & 0x7f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camel_and_snake() {
        let t = tokenize("createPaymentIntent");
        assert!(t.contains(&"create".to_string()) && t.contains(&"payment".to_string()));
        assert_eq!(stem("payment"), "payment");
        let t = tokenize("create_payment_intent");
        assert!(t.contains(&"create".to_string()) && t.contains(&"intent".to_string()));
        let t = tokenize("S3GetObject");
        assert!(t.contains(&"s3".to_string()) || t.iter().any(|x| x == "object"));
    }

    #[test]
    fn query_expands_abbrev() {
        let t = tokenize_query("refund duplicate tx");
        assert!(t.iter().any(|x| x.contains("transact") || x == "payment"));
        let t = tokenize_query("open a pr");
        assert!(t.iter().any(|x| x == "pull"));
    }

    #[test]
    fn stopwords_dropped() {
        let t = tokenize("the refund for a charge");
        assert!(!t.iter().any(|x| x == "the" || x == "for"));
        assert!(t.contains(&"refund".to_string()));
    }
}
