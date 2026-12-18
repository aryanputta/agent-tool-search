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
#print axioms AgentToolSearch.Scoring.termScore_nonneg
#print axioms AgentToolSearch.Scoring.termScore_mono_tf
#print axioms AgentToolSearch.Scoring.termScore_strict_tf
#print axioms AgentToolSearch.Scoring.abstain_empty
#print axioms AgentToolSearch.Scoring.abstain_below_threshold
#print axioms AgentToolSearch.Scoring.canonical_rank_unique
#print axioms AgentToolSearch.Scoring.ranking_total_order
#print axioms AgentToolSearch.Rbac.rbac_sound
#print axioms AgentToolSearch.Cost.tail_cheaper_iff
#print axioms AgentToolSearch.Cost.zeroDialogue_searchHop_naive_wins
#print axioms AgentToolSearch.Cost.dialogue_tail_wins
