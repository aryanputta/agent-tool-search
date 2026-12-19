# tool-search / agent-tool-search

Sub-millisecond Rust retrieval over MCP / OpenAPI **tool schemas**, so an agent loads a handful of tools per turn instead of stuffing thousands of JSON schemas into the prompt — and so **multi-turn sessions keep the LLM prompt cache**.

`std` only. No embeddings, no GPU. BM25F + inverted trigrams + int8 hashed-vector rerank, RBAC namespace masks, calibrated abstention.

Also in-tree: Lean 4 proofs (`proofs/`), a zero-dep C11 library (`c/`), and the `agent-tool-search` CLI (`query`, `session`, `serve`, `verify`, `bench`).

## KV-cache bottleneck

| Approach | What the model sees | Failure mode |
| --- | --- | --- |
| Full catalog dump | every tool JSON, every turn | prompt tokens scale with *N*; $ and TTFT follow |
| Naive per-turn top-*k* | a new tool list each turn | tiny prompt, **prefix cache bust** when top-*k* changes |
| Top-header append-only | growing tool list in the header | 100% *tool-block* prefix; full-prompt prefix dies when new tools splice *before* dialogue |
| **Tail-injected deferred** | frozen `[system + tool_search]`; new schemas only at the **tail** of turn *t* | 100% full-prompt prefix; earlier-turn tools stay available |

**Headline (this VM, verified):** N=20,000 tools → hybrid **657 µs p50** vs grep **3139 µs**, **527 vs 2.4M tokens/query**. Native BFCL multi-turn (129 tools): TailInjected **100% prefix hit**, **$11.15 Anth / 1k sessions** vs dump **$81.75**. With 2,000-token tool results + search hop: Tail **$62.23** vs Naive **$84.78** Anth/1k. Full synthetic / BFCL / ToolRet / production-realism tables: **[BENCHMARKS.md](BENCHMARKS.md)**.

## Install

```bash
git clone https://github.com/aryanputta/agent-tool-search
cd agent-tool-search
./install.sh                          # cargo install --path .
# or: cargo install --path .
# or: cargo install --git https://github.com/aryanputta/agent-tool-search
```

`make build` · `make test` · `make test-c` · `make prove` · `make verify` · `make bench` · `make install` · `make install-c`.

## Query

```bash
agent-tool-search query "refund a duplicate card charge"
agent-tool-search query --catalog data/sample-catalog.jsonl --namespaces stripe,github --top-k 5 --json -- "open a pr"
agent-tool-search query --catalog ./openapi.json -- "create refund"
agent-tool-search query --catalog ./catalog/ --top-k 5 -- "refund policy"
```

`--catalog` is a file or directory of `.json` / `.jsonl` (MCP `tools/list`, Anthropic tools, OpenAI functions, OpenAPI 3 / Swagger, or generic JSON). Legacy: `tool-search search --n 2000 --k 5 --query "..."`.

## Serve

```bash
agent-tool-search serve --bind 127.0.0.1:8788
# POST /v1/search          {"query":"...","top_k":5,"namespaces":["github"]}
# POST /v1/sessions/{id}/search
# GET  /health
agent-tool-search serve --mcp-stdio --catalog data/sample-catalog.jsonl
```

Playground: `cargo run --release --bin tool-search-server` (`BIND=0.0.0.0:8787`).

```rust
use tool_search::hybrid::HybridIndex;
use tool_search::session::{SessionOpts, ToolSession};

let idx = HybridIndex::build(&tools);
let mut sess = ToolSession::tail_injected("s1", SessionOpts { k: 5, ..Default::default() });
let turn = sess.search_turn(&tools, &idx, "refund a duplicate card charge");
```

## Bench

```bash
agent-tool-search bench --quick
agent-tool-search bench --tools 128 --turns 8 --dialogue-tokens 80 --include-search-hop
./bench/demo.sh --sizes 500,2000,5000,10000,20000
./bench/run_multiturn_benchmark.sh
./bench/run_production_benchmark.sh
```

`--dialogue-tokens 0` is the short-chat regime where the extra search hop can make TailInjected more expensive than Naive; non-zero dialogue is where TailInjected dominates. Tables: [BENCHMARKS.md](BENCHMARKS.md).

## Lean 4 proofs (`proofs/`)

elan `leanprover/lean4:v4.15.0`, **Init only** (no Mathlib). `cd proofs && lake build && lake exe verify-spec ../spec/diff_vectors.txt` (or `make prove`). **No `sorry` / `admit` / custom axioms.** `#print axioms` in `Axioms.lean` (Lean built-ins `propext` / `Quot.sound` / `Classical.choice` only). Shared checker: `spec/diff_vectors.txt`.

| Theorem | File | Claim |
| --- | --- | --- |
| `TailInjectedDeferred` / `_strict` / `scanTail_chain` | `PrefixCache.lean` | Tail-injected next prompt is a `List.IsPrefix` of the previous (`prev ++ suffix`) |
| `TopHeaderAppend` / `NaiveActiveSet` | | Splicing a tool before dialogue, or changing the top-k header, breaks `IsPrefix` |
| `lcpLen_tailInjected` | | `lcpLen prev (prev ++ suffix) = prev.length` — 100% KV prefix hit |
| `lcpLen_topHeaderAppend` | | LCP stops at `sys ++ tools`; **0** dialogue tokens survive |
| `lcpLen_naiveActiveSet` | | LCP is `sys.length`; **0** tool and **0** dialogue tokens survive |
| `termScore_nonneg` / `_mono_tf` / `_strict_tf` | `Scoring.lean` | BM25F rational score ≥ 0; monotone / strict in `tf` |
| `abstain_empty` / `abstain_below_threshold` | | Empty matches or all scores `< θ` retrieve `[]` |
| `better_trans` / `better_asymm` | | Score-desc, `tool_id`-asc is a strict order |
| `rank_sorted` / `rank_mem_iff` / `rank_length` | | Insertion-sort ranking is `Sorted better`, same elements and length |
| `sorted_unique_of_same_elements` / `canonical_rank_unique` | | A strict `better`-sorted permutation is unique |
| `wand_block_prune_sound` | | Block-Max WAND: if every doc in a block has score `≤ U < τ`, skipping the block drops no true top-`k` hit |
| `rbac_sound` | `Rbac.lean` | Every returned tool has `ns ∈ allow` |
| `tail_naive_decomp` / `tail_cheaper_iff` | `Cost.lean` | Exact doubled multi-turn costs; Tail cheaper iff `n(n-1)(w-r)D + 2wn Hn` beats overhead |
| `dialogue_cache_savings_general` | | **∀ n ≥ 2**: quadratic cache-savings `n(n-1)(w-r)D` > overhead ⇒ Tail < Naive |
| `asymptotic_tail_dominance` | | **∀ n ≥ N₀** once `r < w` **and** `r S < (w-r) D` (schema rereads vs dialogue savings) |
| `zeroDialogue_general_naive_wins` | | **∀ n ≥ 1**, `D = 0`, `H ≤ S+E` ⇒ Naive ≤ Tail (extra search hop) |
| `anthropic_break_even_coeff` / `anthropic_asymptotic_dominance` | | Anthropic `w=25, r=2`: asymptotic Tail win iff **`2 S < 23 D`** |

## C11

```bash
make -C c CC=gcc          # libagent_tool_search.a/.so and ats-c
make test-c               # ASan+UBSan invariant tests
make install-c            # PREFIX=/usr/local
ats-c query --query "refund a charge"
pkg-config --cflags --libs agent_tool_search
```

## Layout

| path | role |
| --- | --- |
| `src/bin/agent_tool_search.rs` | CLI: query / session / serve / verify / bench |
| `src/core_spec.rs` | Integer spec shared with Lean 4 and C11 |
| `proofs/` | Lean 4 (KV prefix, BM25F, ranking, WAND, RBAC, cost) |
| `c/` | Zero-dep C11 library + `ats-c` + ASan tests |
| `spec/diff_vectors.txt` | Differential vectors (Rust ↔ C ↔ Lean) |
| `BENCHMARKS.md` | Full synthetic / BFCL / ToolRet / production-realism tables |
| `data/sample-catalog.jsonl` | Bundled catalog for `query` |
| `src/{schema,tokenize,bm25,hybrid,session,eval}.rs` | Index, fusion, sessions, metrics |
| `bench/` | `demo.sh`, dataset fetch, multi-turn + production scripts |
| `src/bin/server.rs` + `static/index.html` | HTTP playground |

Zero runtime crate dependencies. Dataset fetch uses Python + `pyarrow` for HuggingFace parquet.
