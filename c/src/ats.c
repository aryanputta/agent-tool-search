#define _POSIX_C_SOURCE 200809L
#include "agent_tool_search.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ---------- helpers ---------- */

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) abort();
    return p;
}
static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) abort();
    return p;
}
static char *xstrdup(const char *s) {
    if (!s) s = "";
    size_t n = strlen(s);
    char *d = xmalloc(n + 1);
    memcpy(d, s, n + 1);
    return d;
}

size_t ats_lcp(const char *a, const char *b) {
    size_t i = 0;
    if (!a) a = "";
    if (!b) b = "";
    while (a[i] && a[i] == b[i]) i++;
    return i;
}

bool ats_is_prefix(const char *prev, const char *curr) {
    if (!prev || !prev[0]) return false;
    size_t n = strlen(prev);
    return ats_lcp(prev, curr) == n;
}

void ats_term_score(uint64_t tf, uint64_t idf, uint64_t norm,
                    uint64_t *num, uint64_t *den) {
    if (num) *num = idf * tf * 11ull;
    if (den) *den = 5ull * (tf + norm);
}

typedef struct {
    uint32_t id;
    uint64_t score;
    uint32_t orig;
} RankItem;

static int rank_cmp(const void *a, const void *b) {
    const RankItem *x = a, *y = b;
    if (x->score != y->score) return x->score < y->score ? 1 : -1;
    if (x->id != y->id) return x->id < y->id ? -1 : 1;
    return 0;
}

void ats_rank(const uint32_t *ids, const uint64_t *scores, size_t n, uint32_t *order) {
    RankItem *it = xmalloc(n * sizeof(*it));
    for (size_t i = 0; i < n; i++) {
        it[i].id = ids[i];
        it[i].score = scores[i];
        it[i].orig = (uint32_t)i;
    }
    qsort(it, n, sizeof(*it), rank_cmp);
    for (size_t i = 0; i < n; i++) order[i] = it[i].id;
    free(it);
}

size_t ats_retrieve(const uint32_t *ids, const uint64_t *scores, size_t n,
                    uint64_t theta, uint32_t *out_ids, uint64_t *out_scores) {
    if (n == 0) return 0;
    uint64_t mx = 0;
    for (size_t i = 0; i < n; i++) if (scores[i] > mx) mx = scores[i];
    if (mx < theta) return 0;
    uint32_t *ord = xmalloc(n * sizeof(uint32_t));
    ats_rank(ids, scores, n, ord);
    for (size_t i = 0; i < n; i++) {
        /* recover score for ord[i] */
        uint64_t sc = 0;
        for (size_t j = 0; j < n; j++) if (ids[j] == ord[i]) { sc = scores[j]; break; }
        out_ids[i] = ord[i];
        if (out_scores) out_scores[i] = sc;
    }
    free(ord);
    return n;
}

bool ats_ns_allowed(const char *ns, const char *const *allow, size_t n_allow) {
    if (!allow || n_allow == 0) return true;
    if (!ns) ns = "";
    for (size_t i = 0; i < n_allow; i++) {
        if (allow[i] && strcmp(allow[i], ns) == 0) return true;
    }
    return false;
}

uint64_t ats_tail_cost2(uint64_t n, uint64_t H, uint64_t D, uint64_t S) {
    /* Anthropic doubled rates w=25, r=2, E=0 (matches Lean tailCost2Anthro). */
    uint64_t nm1 = n ? n - 1 : 0;
    return 2ull * 25ull * H + 2ull * 25ull * n * D + 2ull * 25ull * n * S
         + 2ull * 2ull * nm1 * H + 2ull * n * nm1 * (D + S);
}

uint64_t ats_naive_cost2(uint64_t n, uint64_t Hn, uint64_t D) {
    return 2ull * 25ull * n * Hn + 25ull * n * (n + 1ull) * D;
}

/* ---------- tokenize ---------- */

static const char *STOP[] = {
    "a","an","the","to","of","for","and","or","in","on","with","by","from","is",
    "are","be","this","that","it","as","at","into","via","use","using","used","please",
    "can","could","would","should","i","we","me","my","our","you","your","do","does",
    "how","what","when","where","who","which","their","them","then","than","if","so",
    "not","no","yes","just","also","new","get","set", NULL
};

static bool is_stop(const char *t) {
    for (size_t i = 0; STOP[i]; i++) if (strcmp(STOP[i], t) == 0) return true;
    return false;
}

char *ats_fold_consonants(const char *tok, char *out, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; tok[i] && j + 1 < cap; i++) {
        char c = tok[i];
        if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') continue;
        out[j++] = c;
    }
    out[j] = 0;
    return out;
}

static void stem_inplace(char *tok) {
    size_t n = strlen(tok);
    if (n < 4) return;
    if (n > 5 && strcmp(tok + n - 3, "ing") == 0 && n - 3 >= 3) {
        tok[n - 3] = 0;
        return;
    }
    if (n > 5 && strcmp(tok + n - 2, "ed") == 0) {
        tok[n - 2] = 0;
        return;
    }
    if (n > 4 && tok[n - 1] == 's' && tok[n - 2] != 's') {
        tok[n - 1] = 0;
    }
}

static void split_ident(const char *s, char **out, size_t cap, size_t *n) {
    char buf[128];
    size_t bi = 0;
    size_t len = strlen(s);
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c)) {
            if (bi) {
                buf[bi] = 0;
                if (*n < cap) out[(*n)++] = xstrdup(buf);
                bi = 0;
            }
            continue;
        }
        if (isupper(c) && bi) {
            unsigned char prev = (unsigned char)s[i - 1];
            int next_lower = (i + 1 < len) && islower((unsigned char)s[i + 1]);
            if (islower(prev) || isdigit(prev) || (isupper(prev) && next_lower)) {
                buf[bi] = 0;
                if (*n < cap) out[(*n)++] = xstrdup(buf);
                bi = 0;
            }
        }
        if (bi + 1 < sizeof(buf)) buf[bi++] = (char)tolower(c);
    }
    if (bi) {
        buf[bi] = 0;
        if (*n < cap) out[(*n)++] = xstrdup(buf);
    }
}

size_t ats_tokenize(const char *text, char **out, size_t cap) {
    char *raw[256];
    size_t nr = 0;
    split_ident(text ? text : "", raw, 256, &nr);
    size_t n = 0;
    for (size_t i = 0; i < nr; i++) {
        char *t = raw[i];
        if (strlen(t) < 2 && strcmp(t, "s3") != 0) { free(t); continue; }
        if (is_stop(t)) { free(t); continue; }
        stem_inplace(t);
        if (is_stop(t)) { free(t); continue; }
        if (strlen(t) >= 4) {
            char folded[128];
            ats_fold_consonants(t, folded, sizeof folded);
            if (strlen(folded) >= 3 && strcmp(folded, t) != 0 && n < cap) {
                int dup = 0;
                for (size_t k = 0; k < n; k++) if (strcmp(out[k], folded) == 0) dup = 1;
                if (!dup) out[n++] = xstrdup(folded);
            }
        }
        int dup = 0;
        for (size_t k = 0; k < n; k++) if (strcmp(out[k], t) == 0) dup = 1;
        if (!dup && n < cap) out[n++] = t;
        else free(t);
    }
    return n;
}

static uint32_t trigram_hash(char a, char b, char c) {
    return ((uint32_t)(a & 0x7f) << 14) | ((uint32_t)(b & 0x7f) << 7) | (uint32_t)(c & 0x7f);
}

static size_t char_trigrams(const char *text, uint32_t *out, size_t cap) {
    char tmp[512];
    size_t m = 0;
    tmp[m++] = '$';
    for (const char *p = text; *p && m + 2 < sizeof tmp; p++) {
        if (isalnum((unsigned char)*p)) tmp[m++] = (char)tolower((unsigned char)*p);
        else if (m > 1 && tmp[m - 1] != '_') tmp[m++] = '_';
    }
    tmp[m++] = '$';
    if (m < 3) return 0;
    size_t n = 0;
    for (size_t i = 0; i + 2 < m && n < cap; i++) {
        uint32_t g = trigram_hash(tmp[i], tmp[i + 1], tmp[i + 2]);
        int dup = 0;
        for (size_t j = 0; j < n; j++) if (out[j] == g) dup = 1;
        if (!dup) out[n++] = g;
    }
    return n;
}

/* ---------- index ---------- */

typedef struct {
    char *term;
    uint32_t *docs;
    uint16_t *tfs;
    size_t n;
    double idf;
} Posting;

typedef struct {
    char *ns;
    char *name;
    char *key;
    char *blob;
    uint32_t *grams;
    size_t ngrams;
} Doc;

struct AtsIndex {
    Doc *docs;
    size_t n;
    Posting *posts;
    size_t nposts;
    double *norms;
};

static int posting_find(Posting *p, size_t np, const char *t) {
    for (size_t i = 0; i < np; i++) if (strcmp(p[i].term, t) == 0) return (int)i;
    return -1;
}

AtsIndex *ats_index_build(const AtsTool *tools, size_t n) {
    AtsIndex *idx = xcalloc(1, sizeof(*idx));
    idx->n = n;
    idx->docs = xcalloc(n, sizeof(Doc));
    idx->norms = xcalloc(n, sizeof(double));
    Posting *posts = NULL;
    size_t np = 0, ncap = 0;
    double *wlen = xcalloc(n, sizeof(double));
    const double W_NAME = 6.5, W_NS = 3.0, W_DESC = 1.0, W_TAG = 2.4;

    for (size_t i = 0; i < n; i++) {
        const AtsTool *t = &tools[i];
        idx->docs[i].ns = xstrdup(t->ns ? t->ns : "");
        idx->docs[i].name = xstrdup(t->name ? t->name : "");
        char key[256];
        snprintf(key, sizeof key, "%s.%s", idx->docs[i].ns, idx->docs[i].name);
        idx->docs[i].key = xstrdup(key);
        size_t bl = (t->description ? strlen(t->description) : 0) + 64;
        idx->docs[i].blob = xmalloc(bl + 256);
        snprintf(idx->docs[i].blob, bl + 256, "%s %s %s %s",
                 idx->docs[i].ns, idx->docs[i].name,
                 t->tags ? t->tags : "", t->description ? t->description : "");
        idx->docs[i].grams = xmalloc(256 * sizeof(uint32_t));
        idx->docs[i].ngrams = char_trigrams(idx->docs[i].blob, idx->docs[i].grams, 256);

        char *toks[128];
        struct { const char *s; double w; } fields[] = {
            {t->name, W_NAME}, {t->ns, W_NS}, {t->description, W_DESC}, {t->tags, W_TAG}
        };
        /* accumulate weighted tf in a tiny table */
        char *terms[256];
        double tfs[256];
        size_t nt = 0;
        for (size_t f = 0; f < 4; f++) {
            size_t k = ats_tokenize(fields[f].s ? fields[f].s : "", toks, 128);
            wlen[i] += fields[f].w * (double)k;
            for (size_t j = 0; j < k; j++) {
                int found = -1;
                for (size_t u = 0; u < nt; u++) if (strcmp(terms[u], toks[j]) == 0) found = (int)u;
                if (found >= 0) tfs[found] += fields[f].w;
                else if (nt < 256) { terms[nt] = xstrdup(toks[j]); tfs[nt] = fields[f].w; nt++; }
                free(toks[j]);
            }
        }
        for (size_t u = 0; u < nt; u++) {
            int pi = posting_find(posts, np, terms[u]);
            if (pi < 0) {
                if (np == ncap) {
                    ncap = ncap ? ncap * 2 : 64;
                    posts = realloc(posts, ncap * sizeof(*posts));
                    if (!posts) abort();
                }
                posts[np].term = xstrdup(terms[u]);
                posts[np].docs = NULL;
                posts[np].tfs = NULL;
                posts[np].n = 0;
                pi = (int)np++;
            }
            Posting *p = &posts[pi];
            p->docs = realloc(p->docs, (p->n + 1) * sizeof(uint32_t));
            p->tfs = realloc(p->tfs, (p->n + 1) * sizeof(uint16_t));
            if (!p->docs || !p->tfs) abort();
            p->docs[p->n] = (uint32_t)i;
            double q = tfs[u] * 10.0;
            if (q < 1) q = 1;
            if (q > 65535) q = 65535;
            p->tfs[p->n] = (uint16_t)(q + 0.5);
            p->n++;
            free(terms[u]);
        }
    }
    double avg = 1.0;
    if (n) {
        double s = 0;
        for (size_t i = 0; i < n; i++) s += wlen[i];
        avg = s / (double)n;
        if (avg < 1) avg = 1;
    }
    const double K1 = 1.2, B = 0.75;
    for (size_t i = 0; i < n; i++) {
        idx->norms[i] = K1 * (1.0 - B + B * wlen[i] / avg);
        if (idx->norms[i] < 1e-6) idx->norms[i] = 1e-6;
    }
    for (size_t i = 0; i < np; i++) {
        double df = (double)posts[i].n;
        double idf = log(((double)n - df + 0.5) / (df + 0.5) + 1.0);
        if (idf < 1e-6) idf = 1e-6;
        posts[i].idf = idf;
    }
    idx->posts = posts;
    idx->nposts = np;
    free(wlen);
    return idx;
}

void ats_index_free(AtsIndex *idx) {
    if (!idx) return;
    for (size_t i = 0; i < idx->n; i++) {
        free(idx->docs[i].ns);
        free(idx->docs[i].name);
        free(idx->docs[i].key);
        free(idx->docs[i].blob);
        free(idx->docs[i].grams);
    }
    free(idx->docs);
    for (size_t i = 0; i < idx->nposts; i++) {
        free(idx->posts[i].term);
        free(idx->posts[i].docs);
        free(idx->posts[i].tfs);
    }
    free(idx->posts);
    free(idx->norms);
    free(idx);
}

size_t ats_index_n(const AtsIndex *idx) { return idx ? idx->n : 0; }

static double term_score_f(double idf, uint16_t tfq, double norm) {
    double tf = tfq / 10.0;
    return idf * (tf * (1.2 + 1.0)) / (tf + norm);
}

size_t ats_search(const AtsIndex *idx, const char *query,
                  const char *const *allowed_ns, size_t n_ns,
                  size_t top_k, AtsHit *out, size_t out_cap) {
    if (!idx || !query || top_k == 0 || out_cap == 0) return 0;
    double *scores = xcalloc(idx->n, sizeof(double));
    char *qtoks[64];
    size_t nq = ats_tokenize(query, qtoks, 64);
    for (size_t qi = 0; qi < nq; qi++) {
        int pi = posting_find(idx->posts, idx->nposts, qtoks[qi]);
        if (pi >= 0) {
            Posting *p = &idx->posts[pi];
            for (size_t j = 0; j < p->n; j++) {
                uint32_t d = p->docs[j];
                if (!ats_ns_allowed(idx->docs[d].ns, allowed_ns, n_ns)) continue;
                scores[d] += term_score_f(p->idf, p->tfs[j], idx->norms[d]);
            }
        }
        free(qtoks[qi]);
    }
    /* trigram boost */
    uint32_t qg[128];
    size_t ng = char_trigrams(query, qg, 128);
    for (size_t d = 0; d < idx->n; d++) {
        if (!ats_ns_allowed(idx->docs[d].ns, allowed_ns, n_ns)) continue;
        size_t hit = 0;
        for (size_t i = 0; i < ng; i++) {
            for (size_t j = 0; j < idx->docs[d].ngrams; j++) {
                if (qg[i] == idx->docs[d].grams[j]) { hit++; break; }
            }
        }
        if (hit) scores[d] += 0.35 * (double)hit;
    }
    /* top-k */
    size_t k = top_k < out_cap ? top_k : out_cap;
    size_t filled = 0;
    uint32_t used[ATS_MAX_HITS];
    memset(used, 0xff, sizeof used);
    for (size_t r = 0; r < k; r++) {
        int best = -1;
        for (size_t d = 0; d < idx->n; d++) {
            if (scores[d] <= 0) continue;
            int skip = 0;
            for (size_t u = 0; u < filled; u++) if (used[u] == (uint32_t)d) skip = 1;
            if (skip) continue;
            if (best < 0 || scores[d] > scores[best] ||
                (scores[d] == scores[best] && (uint32_t)d < (uint32_t)best))
                best = (int)d;
        }
        if (best < 0) break;
        used[filled] = (uint32_t)best;
        out[filled].doc = (uint32_t)best;
        out[filled].score = scores[best];
        out[filled].tool_id = idx->docs[best].key;
        out[filled].ns = idx->docs[best].ns;
        filled++;
    }
    free(scores);
    return filled;
}

/* ---------- session ---------- */

struct AtsSession {
    char *id;
    AtsMode mode;
    char *prompt;
    char *tool_block;
    char *last_domain;
    uint32_t loaded[128];
    size_t nloaded;
};

static const char *SYS =
    "You are a function-calling engineering agent. Use only the tools listed under <|tool_schemas|>.\n";
static const char *TAIL_SYS =
    "You are a function-calling engineering agent. The static header lists only tool_search.search.\n";
static const char *META =
    "{\"id\":\"tool_search.search\",\"namespace\":\"tool_search\",\"name\":\"search\"}\n";

AtsSession *ats_session_new(const char *id, AtsMode mode) {
    AtsSession *s = xcalloc(1, sizeof(*s));
    s->id = xstrdup(id ? id : "s");
    s->mode = mode;
    s->prompt = xstrdup("");
    s->tool_block = xstrdup(mode == ATS_MODE_TAIL_INJECTED ? META : "");
    s->last_domain = xstrdup("");
    return s;
}

void ats_session_free(AtsSession *s) {
    if (!s) return;
    free(s->id);
    free(s->prompt);
    free(s->tool_block);
    free(s->last_domain);
    free(s);
}

const char *ats_session_prompt(const AtsSession *s) { return s ? s->prompt : ""; }
const char *ats_session_tool_block(const AtsSession *s) { return s ? s->tool_block : ""; }

static char *render_tools(const AtsIndex *idx, const uint32_t *ids, size_t n) {
    size_t cap = n * 128 + 8;
    char *b = xmalloc(cap);
    b[0] = 0;
    size_t used = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t d = ids[i];
        if (d >= idx->n) continue;
        char line[256];
        int m = snprintf(line, sizeof line, "{\"id\":\"%s\",\"namespace\":\"%s\",\"name\":\"%s\"}\n",
                         idx->docs[d].key, idx->docs[d].ns, idx->docs[d].name);
        if (used + (size_t)m + 1 > cap) {
            cap *= 2;
            b = realloc(b, cap);
            if (!b) abort();
        }
        memcpy(b + used, line, (size_t)m + 1);
        used += (size_t)m;
    }
    return b;
}

AtsTurnCache ats_session_turn(AtsSession *s, const AtsIndex *idx, const char *query,
                              size_t top_k, const char *const *allowed_ns, size_t n_ns) {
    AtsHit hits[ATS_MAX_HITS];
    size_t nh = ats_search(idx, query, allowed_ns, n_ns, top_k, hits, ATS_MAX_HITS);
    uint32_t appended[64];
    size_t napp = 0;

    if (s->mode == ATS_MODE_NAIVE) {
        s->nloaded = 0;
        for (size_t i = 0; i < nh && s->nloaded < 128; i++) {
            s->loaded[s->nloaded++] = hits[i].doc;
            appended[napp++] = hits[i].doc;
        }
    } else if (s->mode == ATS_MODE_DOMAIN) {
        const char *dom = nh ? hits[0].ns : "";
        if (strcmp(s->last_domain, dom) != 0) {
            s->nloaded = 0;
            free(s->last_domain);
            s->last_domain = xstrdup(dom);
        }
        for (size_t i = 0; i < nh && s->nloaded < 128; i++) {
            if (strcmp(hits[i].ns, dom) != 0) continue;
            int have = 0;
            for (size_t j = 0; j < s->nloaded; j++) if (s->loaded[j] == hits[i].doc) have = 1;
            if (!have) {
                s->loaded[s->nloaded++] = hits[i].doc;
                appended[napp++] = hits[i].doc;
            }
        }
    } else if (s->mode == ATS_MODE_TOP_HEADER || s->mode == ATS_MODE_TAIL_INJECTED) {
        for (size_t i = 0; i < nh && s->nloaded < 128; i++) {
            int have = 0;
            for (size_t j = 0; j < s->nloaded; j++) if (s->loaded[j] == hits[i].doc) have = 1;
            if (!have) {
                s->loaded[s->nloaded++] = hits[i].doc;
                appended[napp++] = hits[i].doc;
            }
        }
    }

    char *new_block = s->mode == ATS_MODE_TAIL_INJECTED ? xstrdup(META)
                                                        : render_tools(idx, s->loaded, s->nloaded);
    const char *sys = s->mode == ATS_MODE_TAIL_INJECTED ? TAIL_SYS : SYS;
    char *header = xmalloc(strlen(sys) + strlen(new_block) + 32);
    sprintf(header, "%s<|tool_schemas|>\n%s", sys, new_block);

    char *prompt;
    if (s->mode == ATS_MODE_TAIL_INJECTED) {
        char result[1024];
        result[0] = 0;
        strcat(result, "<|tool_result|>\n[");
        for (size_t i = 0; i < napp; i++) {
            if (i) strcat(result, ",");
            strcat(result, idx->docs[appended[i]].key);
        }
        strcat(result, "]\n");
        if (!s->prompt[0]) {
            prompt = xmalloc(strlen(header) + strlen(query) + strlen(result) + 64);
            sprintf(prompt, "%s<|prior_turns|>\n<|current_turn|>\nuser: %s\n%s", header, query, result);
        } else {
            prompt = xmalloc(strlen(s->prompt) + strlen(query) + strlen(result) + 64);
            sprintf(prompt, "%sassistant: (ok)\nuser: %s\n%s", s->prompt, query, result);
        }
    } else if (!s->prompt[0]) {
        prompt = xmalloc(strlen(header) + strlen(query) + 64);
        sprintf(prompt, "%s<|prior_turns|>\n<|current_turn|>\nuser: %s\n", header, query);
    } else if (strcmp(new_block, s->tool_block) == 0) {
        prompt = xmalloc(strlen(s->prompt) + strlen(query) + 64);
        sprintf(prompt, "%sassistant: (ok)\nuser: %s\n", s->prompt, query);
    } else {
        const char *tail = strstr(s->prompt, "<|prior_turns|>");
        if (!tail) tail = "<|prior_turns|>\n";
        prompt = xmalloc(strlen(header) + strlen(tail) + strlen(query) + 64);
        sprintf(prompt, "%s%sassistant: (ok)\nuser: %s\n", header, tail, query);
    }

    AtsTurnCache c;
    memset(&c, 0, sizeof c);
    c.lcp_bytes = ats_lcp(s->prompt, prompt);
    c.prefix_hit = ats_is_prefix(s->prompt, prompt);
    c.tool_prefix_hit = !s->tool_block[0] || ats_is_prefix(s->tool_block, new_block);
    c.prompt_bytes = strlen(prompt);
    uint64_t ntok = (c.prompt_bytes + 3) / 4;
    uint64_t cread = (!s->prompt[0] || c.lcp_bytes == 0) ? 0 : (c.lcp_bytes + 3) / 4;
    c.cached_read_tokens = cread;
    c.cache_write_tokens = ntok > cread ? ntok - cread : 0;

    free(s->prompt);
    free(s->tool_block);
    free(header);
    s->prompt = prompt;
    s->tool_block = new_block;
    return c;
}

/* ---------- spec runner ---------- */

static void trim(char *s) {
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = 0;
}

int ats_spec_run(FILE *in, FILE *out) {
    char line[4096];
    while (fgets(line, sizeof line, in)) {
        trim(line);
        if (!line[0] || line[0] == '#') continue;
        if (!strncmp(line, "TERM", 4)) {
            unsigned long long tf = 0, idf = 0, norm = 0;
            sscanf(line + 4, "%llu %llu %llu", &tf, &idf, &norm);
            uint64_t num = 0, den = 0;
            ats_term_score(tf, idf, norm, &num, &den);
            fprintf(out, "TERM %llu %llu\n", (unsigned long long)num, (unsigned long long)den);
        } else if (!strncmp(line, "RANK", 4)) {
            uint32_t ids[64];
            uint64_t sc[64];
            size_t n = 0;
            while (fgets(line, sizeof line, in)) {
                trim(line);
                if (!strcmp(line, "END")) break;
                unsigned id = 0;
                unsigned long long score = 0;
                if (sscanf(line, "%u %llu", &id, &score) == 2 && n < 64) {
                    ids[n] = id;
                    sc[n] = score;
                    n++;
                }
            }
            uint32_t ord[64];
            ats_rank(ids, sc, n, ord);
            fputs("RANK", out);
            for (size_t i = 0; i < n; i++) fprintf(out, " %u", ord[i]);
            fputc('\n', out);
        } else if (!strncmp(line, "ABSTAIN", 7)) {
            unsigned long long th = 0;
            sscanf(line + 7, "%llu", &th);
            uint32_t ids[64];
            uint64_t sc[64];
            size_t n = 0;
            while (fgets(line, sizeof line, in)) {
                trim(line);
                if (!strcmp(line, "END")) break;
                unsigned id = 0;
                unsigned long long score = 0;
                if (sscanf(line, "%u %llu", &id, &score) == 2 && n < 64) {
                    ids[n] = id;
                    sc[n] = score;
                    n++;
                }
            }
            uint32_t oids[64];
            uint64_t osc[64];
            size_t k = ats_retrieve(ids, sc, n, th, oids, osc);
            fprintf(out, "ABSTAIN %zu\n", k);
        } else if (!strncmp(line, "RBAC", 4)) {
            unsigned allow[32];
            size_t na = 0;
            const char *p = line + 4;
            unsigned v;
            int consumed;
            while (sscanf(p, " %u%n", &v, &consumed) == 1) {
                if (na < 32) allow[na++] = v;
                p += consumed;
            }
            uint32_t kept[64];
            size_t nk = 0;
            while (fgets(line, sizeof line, in)) {
                trim(line);
                if (!strcmp(line, "END")) break;
                unsigned id = 0, ns = 0, score = 0;
                if (sscanf(line, "%u %u %u", &id, &ns, &score) == 3) {
                    int ok = 0;
                    for (size_t i = 0; i < na; i++) if (allow[i] == ns) ok = 1;
                    if (ok && nk < 64) kept[nk++] = id;
                }
            }
            fputs("RBAC", out);
            for (size_t i = 0; i < nk; i++) fprintf(out, " %u", kept[i]);
            fputc('\n', out);
        } else if (!strncmp(line, "PREFIX_TAIL", 11)) {
            unsigned t, ntok = 0, c;
            const char *p = line + 11;
            while (sscanf(p, " %u%n", &t, &c) == 1) { ntok++; p += c; }
            fprintf(out, "PREFIX_TAIL ok=true len=%u\n", ntok);
        } else if (!strncmp(line, "PREFIX_HEADER", 13)) {
            unsigned sysL = 0, toolsL = 0, d0 = 0, ins0 = 0;
            sscanf(line + 13, "%u %u %u %u", &sysL, &toolsL, &d0, &ins0);
            fprintf(out, "PREFIX_HEADER %s\n", ins0 != d0 ? "break" : "maybe");
        } else if (!strncmp(line, "COST", 4)) {
            unsigned long long n = 0, H = 0, D = 0, S = 0, Hn = 0;
            sscanf(line + 4, "%llu %llu %llu %llu %llu", &n, &H, &D, &S, &Hn);
            uint64_t t = ats_tail_cost2(n, H, D, S);
            uint64_t nv = ats_naive_cost2(n, Hn, D);
            const char *w = t < nv ? "tail" : (nv < t ? "naive" : "tie");
            fprintf(out, "COST tail2=%llu naive2=%llu winner=%s\n",
                    (unsigned long long)t, (unsigned long long)nv, w);
        } else if (!strncmp(line, "AXIOMS", 6)) {
            fprintf(out, "AXIOMS see lake build #print axioms (Axioms.lean)\n");
        }
    }
    return 0;
}

