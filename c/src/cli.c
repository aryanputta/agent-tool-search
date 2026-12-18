#define _POSIX_C_SOURCE 200809L
#include "agent_tool_search.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static AtsTool SAMPLE[] = {
    {0, "stripe", "create_refund", "Refund a card charge or payment intent", "payments refund card"},
    {1, "stripe", "create_payment_intent", "Create a PaymentIntent to collect a card payment", "payments charge"},
    {2, "github", "create_pull_request", "Open a pull request against a repository", "vcs pr github"},
    {3, "github", "request_reviewers", "Request reviewers on a pull request", "vcs review"},
    {4, "k8s", "rollout_restart", "Restart a kubernetes deployment rollout", "k8s deploy"},
    {5, "k8s", "get_pods", "List pods in a namespace", "k8s pods"},
    {6, "slack", "post_message", "Send a slack message to a channel", "chat slack"},
    {7, "ramp", "block_vendor_payout", "Freeze a suspicious vendor payout", "spend vendor"},
    {8, "postgres", "explain_query", "EXPLAIN a SQL query", "db sql"},
    {9, "aws", "s3_get_object", "Download an object from S3", "aws s3"},
};

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

static int cmd_query(int argc, char **argv) {
    const char *q = NULL;
    size_t k = 5;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--k") && i + 1 < argc) k = (size_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--query") && i + 1 < argc) q = argv[++i];
        else if (argv[i][0] != '-') q = argv[i];
    }
    if (!q) {
        fprintf(stderr, "ats-c query --query \"...\"\n");
        return 2;
    }
    AtsIndex *idx = ats_index_build(SAMPLE, sizeof SAMPLE / sizeof SAMPLE[0]);
    AtsHit hits[16];
    uint64_t t0 = now_us();
    size_t n = ats_search(idx, q, NULL, 0, k, hits, 16);
    uint64_t us = now_us() - t0;
    printf("query: %s\nlatency: %llu µs  hits: %zu\n", q, (unsigned long long)us, n);
    for (size_t i = 0; i < n; i++) {
        printf("  %zu.  %-32s  %.4f\n", i + 1, hits[i].tool_id, hits[i].score);
    }
    ats_index_free(idx);
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    size_t turns = 8;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--turns") && i + 1 < argc) turns = (size_t)atoi(argv[++i]);
    }
    const char *qs[] = {
        "refund a duplicate card charge",
        "open a github pull request",
        "k8s rollout restart",
        "freeze vendor payout",
        "send slack message",
    };
    size_t nq = sizeof qs / sizeof qs[0];
    AtsIndex *idx = ats_index_build(SAMPLE, sizeof SAMPLE / sizeof SAMPLE[0]);
    uint64_t lat[256];
    size_t nl = 0;
    for (size_t i = 0; i < 40 && nl < 256; i++) {
        AtsHit hits[8];
        uint64_t t0 = now_us();
        ats_search(idx, qs[i % nq], NULL, 0, 5, hits, 8);
        lat[nl++] = now_us() - t0;
    }
    /* p50 */
    for (size_t i = 0; i < nl; i++)
        for (size_t j = i + 1; j < nl; j++)
            if (lat[j] < lat[i]) { uint64_t t = lat[i]; lat[i] = lat[j]; lat[j] = t; }
    uint64_t p50 = lat[nl / 2];
    uint64_t p95 = lat[(size_t)(nl * 0.95) >= nl ? nl - 1 : (size_t)(nl * 0.95)];
    printf("ats-c bench  catalog=%zu  queries=%zu  p50=%llu µs  p95=%llu µs\n",
           ats_index_n(idx), nl, (unsigned long long)p50, (unsigned long long)p95);

    AtsMode modes[] = {ATS_MODE_NAIVE, ATS_MODE_TOP_HEADER, ATS_MODE_TAIL_INJECTED};
    const char *names[] = {"Naive", "TopHeader", "TailInjected"};
    for (int m = 0; m < 3; m++) {
        AtsSession *s = ats_session_new("b", modes[m]);
        size_t hits = 0, t2 = 0;
        for (size_t t = 0; t < turns; t++) {
            AtsTurnCache c = ats_session_turn(s, idx, qs[t % nq], 5, NULL, 0);
            if (t >= 1) {
                t2++;
                if (c.prefix_hit) hits++;
            }
        }
        printf("  %-14s  prefix_hit%%=%5.1f  prompt_bytes=%zu\n",
               names[m], t2 ? 100.0 * (double)hits / (double)t2 : 0.0,
               strlen(ats_session_prompt(s)));
        ats_session_free(s);
    }
    ats_index_free(idx);
    return 0;
}

static int cmd_spec(int argc, char **argv) {
    FILE *in = stdin;
    if (argc >= 1) {
        in = fopen(argv[0], "r");
        if (!in) {
            perror(argv[0]);
            return 1;
        }
    }
    int rc = ats_spec_run(in, stdout);
    if (in != stdin) fclose(in);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "ats-c — C11 agent-tool-search engine\n"
                "  ats-c query --query \"refund a charge\"\n"
                "  ats-c bench [--turns N]\n"
                "  ats-c spec [vectors.txt]\n");
        return 2;
    }
    const char *cmd = argv[1];
    if (!strcmp(cmd, "query")) return cmd_query(argc - 2, argv + 2);
    if (!strcmp(cmd, "bench")) return cmd_bench(argc - 2, argv + 2);
    if (!strcmp(cmd, "spec")) return cmd_spec(argc - 2, argv + 2);
    fprintf(stderr, "unknown command %s\n", cmd);
    return 2;
}
