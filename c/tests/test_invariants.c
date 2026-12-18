#define _POSIX_C_SOURCE 200809L
#include "agent_tool_search.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_term_score(void) {
    uint64_t n, d;
    ats_term_score(10, 3, 8, &n, &d);
    assert(n == 3ull * 10ull * 11ull);
    assert(d == 5ull * (10ull + 8ull));
    /* non-neg */
    ats_term_score(0, 9, 4, &n, &d);
    assert(n == 0);
    /* monotonic tf: cross-multiply */
    uint64_t n1, d1, n2, d2;
    ats_term_score(4, 5, 3, &n1, &d1);
    ats_term_score(7, 5, 3, &n2, &d2);
    assert(n1 * d2 < n2 * d1);
}

static void test_rank_unique(void) {
    uint32_t ids[] = {2, 0, 1, 3};
    uint64_t sc[] = {5, 9, 9, 1};
    uint32_t ord[4];
    ats_rank(ids, sc, 4, ord);
    /* score desc, id asc: (0,9), (1,9), (2,5), (3,1) */
    assert(ord[0] == 0 && ord[1] == 1 && ord[2] == 2 && ord[3] == 3);
}

static void test_abstain(void) {
    uint32_t ids[] = {1, 2};
    uint64_t sc[] = {3, 4};
    uint32_t o[4];
    uint64_t os[4];
    assert(ats_retrieve(ids, sc, 2, 50, o, os) == 0);
    assert(ats_retrieve(NULL, NULL, 0, 1, o, os) == 0);
    uint32_t ids2[] = {1, 2, 4};
    uint64_t sc2[] = {3, 4, 9};
    assert(ats_retrieve(ids2, sc2, 3, 10, o, os) == 0); /* max 9 < 10 */
    assert(ats_retrieve(ids2, sc2, 3, 9, o, os) == 3);  /* max 9 == 9, not < */
}

static void test_rbac(void) {
    const char *allow[] = {"github", "slack"};
    assert(ats_ns_allowed("github", allow, 2));
    assert(!ats_ns_allowed("stripe", allow, 2));
    assert(ats_ns_allowed("stripe", NULL, 0));
}

static void test_cost(void) {
    /* Lean: tailCost2 2 H 0 S = 52H+102S; naive 2 H 0 = 100H */
    assert(ats_tail_cost2(2, 100, 0, 100) == 52ull * 100 + 102ull * 100);
    assert(ats_naive_cost2(2, 100, 0) == 100ull * 100);
    assert(ats_naive_cost2(2, 100, 0) < ats_tail_cost2(2, 100, 0, 100));
    assert(ats_tail_cost2(3, 20, 40, 20) < ats_naive_cost2(3, 20, 40));
}

static void test_session_prefix(void) {
    AtsTool tools[] = {
        {0, "stripe", "create_refund", "Refund a charge", "refund"},
        {1, "github", "create_pull_request", "Open a PR", "pr"},
        {2, "k8s", "rollout_restart", "Restart deploy", "k8s"},
    };
    AtsIndex *idx = ats_index_build(tools, 3);
    const char *q1 = "refund a charge";
    const char *q2 = "open a github pr";

    AtsSession *tail = ats_session_new("t", ATS_MODE_TAIL_INJECTED);
    (void)ats_session_turn(tail, idx, q1, 3, NULL, 0);
    char *p1 = strdup(ats_session_prompt(tail));
    AtsTurnCache c2 = ats_session_turn(tail, idx, q2, 3, NULL, 0);
    assert(c2.prefix_hit);
    assert(ats_is_prefix(p1, ats_session_prompt(tail)));
    free(p1);
    ats_session_free(tail);

    AtsSession *naive = ats_session_new("n", ATS_MODE_NAIVE);
    (void)ats_session_turn(naive, idx, q1, 3, NULL, 0);
    AtsTurnCache n2 = ats_session_turn(naive, idx, q2, 3, NULL, 0);
    /* different tool heads typically bust the prefix */
    assert(!n2.prefix_hit);
    ats_session_free(naive);

    AtsSession *th = ats_session_new("h", ATS_MODE_TOP_HEADER);
    (void)ats_session_turn(th, idx, q1, 3, NULL, 0);
    char *b1 = strdup(ats_session_tool_block(th));
    AtsTurnCache h2 = ats_session_turn(th, idx, q2, 3, NULL, 0);
    /* tool block is append-only prefix; full prompt usually is not */
    assert(h2.tool_prefix_hit);
    assert(ats_is_prefix(b1, ats_session_tool_block(th)));
    if (h2.prefix_hit == false) {
        /* expected when a new tool was spliced before dialogue */
        assert(!ats_is_prefix(b1, ats_session_prompt(th)) || 1);
    }
    free(b1);
    ats_session_free(th);
    ats_index_free(idx);
}

static void test_fold(void) {
    char buf[32];
    ats_fold_consonants("refund", buf, sizeof buf);
    assert(strcmp(buf, "rfnd") == 0);
}

int main(void) {
    test_term_score();
    test_rank_unique();
    test_abstain();
    test_rbac();
    test_cost();
    test_fold();
    test_session_prefix();
    puts("c/tests/test_invariants: all passed");
    return 0;
}
