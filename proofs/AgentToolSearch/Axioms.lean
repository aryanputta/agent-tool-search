import AgentToolSearch.PrefixCache
import AgentToolSearch.Scoring
import AgentToolSearch.Rbac
import AgentToolSearch.Cost

/-!
`#print axioms` for every main theorem. `lake build` prints these during
elaboration. Expected: each theorem "does not depend on any axioms"
(or only Lean built-ins such as `propext`, never a custom axiom / `sorryAx`).
-/

#print axioms AgentToolSearch.PrefixCache.TailInjectedDeferred
#print axioms AgentToolSearch.PrefixCache.TailInjectedDeferred_strict
#print axioms AgentToolSearch.PrefixCache.scanTail_chain
#print axioms AgentToolSearch.PrefixCache.TopHeaderAppend
#print axioms AgentToolSearch.PrefixCache.NaiveActiveSet
#print axioms AgentToolSearch.PrefixCache.lcpLen_tailInjected
#print axioms AgentToolSearch.PrefixCache.lcpLen_topHeaderAppend
#print axioms AgentToolSearch.PrefixCache.lcpLen_naiveActiveSet
#print axioms AgentToolSearch.Scoring.termScore_nonneg
#print axioms AgentToolSearch.Scoring.termScore_mono_tf
#print axioms AgentToolSearch.Scoring.termScore_strict_tf
#print axioms AgentToolSearch.Scoring.abstain_empty
#print axioms AgentToolSearch.Scoring.abstain_below_threshold
#print axioms AgentToolSearch.Scoring.better_trans
#print axioms AgentToolSearch.Scoring.better_asymm
#print axioms AgentToolSearch.Scoring.rank_sorted
#print axioms AgentToolSearch.Scoring.rank_mem_iff
#print axioms AgentToolSearch.Scoring.rank_length
#print axioms AgentToolSearch.Scoring.sorted_unique_of_same_elements
#print axioms AgentToolSearch.Scoring.canonical_rank_unique
#print axioms AgentToolSearch.Scoring.ranking_total_order
#print axioms AgentToolSearch.Scoring.wand_block_prune_sound
#print axioms AgentToolSearch.Rbac.rbac_sound
#print axioms AgentToolSearch.Cost.tail_naive_decomp
#print axioms AgentToolSearch.Cost.tail_cheaper_iff
#print axioms AgentToolSearch.Cost.dialogue_cache_savings_general
#print axioms AgentToolSearch.Cost.asymptotic_tail_dominance
#print axioms AgentToolSearch.Cost.zeroDialogue_general_naive_wins
#print axioms AgentToolSearch.Cost.anthropic_break_even_coeff
#print axioms AgentToolSearch.Cost.anthropic_asymptotic_dominance
#print axioms AgentToolSearch.Cost.zeroDialogue_searchHop_naive_wins
