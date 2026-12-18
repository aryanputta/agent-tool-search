#ifndef AGENT_TOOL_SEARCH_H
#define AGENT_TOOL_SEARCH_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ATS_VERSION "0.1.0"
#define ATS_K1_NUM 6
#define ATS_K1_DEN 5
#define ATS_MAX_HITS 64
#define ATS_MAX_NS 32
#define ATS_MAX_QUERY 2048

typedef enum {
    ATS_MODE_NAIVE = 0,
    ATS_MODE_TOP_HEADER = 1,
    ATS_MODE_TAIL_INJECTED = 2,
    ATS_MODE_DOMAIN = 3
} AtsMode;

typedef struct {
    uint32_t id;
    const char *ns;
    const char *name;
    const char *description;
    const char *tags; /* space-separated */
} AtsTool;

typedef struct AtsIndex AtsIndex;
typedef struct AtsSession AtsSession;

typedef struct {
    uint32_t doc;
    double score;
    const char *tool_id;
    const char *ns;
} AtsHit;

typedef struct {
    bool prefix_hit;
    bool tool_prefix_hit;
    size_t lcp_bytes;
    size_t prompt_bytes;
    uint64_t cached_read_tokens;
    uint64_t cache_write_tokens;
} AtsTurnCache;

/* --- rational BM25F term score (matches Lean 4 Scoring) --- */
void ats_term_score(uint64_t tf, uint64_t idf, uint64_t norm,
                    uint64_t *num, uint64_t *den);

/* rank by score desc, id asc; writes n permutation indices into order */
void ats_rank(const uint32_t *ids, const uint64_t *scores, size_t n, uint32_t *order);

/* retrieve: empty or max score < theta → 0 hits */
size_t ats_retrieve(const uint32_t *ids, const uint64_t *scores, size_t n,
                    uint64_t theta, uint32_t *out_ids, uint64_t *out_scores);

bool ats_ns_allowed(const char *ns, const char *const *allow, size_t n_allow);

uint64_t ats_tail_cost2(uint64_t n, uint64_t H, uint64_t D, uint64_t S);
uint64_t ats_naive_cost2(uint64_t n, uint64_t Hn, uint64_t D);

size_t ats_lcp(const char *a, const char *b);
bool ats_is_prefix(const char *prev, const char *curr);

char *ats_fold_consonants(const char *tok, char *out, size_t cap);
size_t ats_tokenize(const char *text, char **out, size_t cap);

AtsIndex *ats_index_build(const AtsTool *tools, size_t n);
void ats_index_free(AtsIndex *idx);
size_t ats_index_n(const AtsIndex *idx);
size_t ats_search(const AtsIndex *idx, const char *query,
                  const char *const *allowed_ns, size_t n_ns,
                  size_t top_k, AtsHit *out, size_t out_cap);

AtsSession *ats_session_new(const char *id, AtsMode mode);
void ats_session_free(AtsSession *s);
AtsTurnCache ats_session_turn(AtsSession *s, const AtsIndex *idx, const char *query,
                              size_t top_k, const char *const *allowed_ns, size_t n_ns);
const char *ats_session_prompt(const AtsSession *s);
const char *ats_session_tool_block(const AtsSession *s);

int ats_spec_run(FILE *in, FILE *out);

#ifdef __cplusplus
}
#endif

#endif /* AGENT_TOOL_SEARCH_H */
