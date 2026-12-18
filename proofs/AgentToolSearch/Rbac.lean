/-!
RBAC namespace soundness: every tool returned by search is in the allow-list.
-/

namespace AgentToolSearch.Rbac

structure Tool where
  id : Nat
  ns : Nat
  score : Nat
  deriving Repr, DecidableEq

def allowed (allow : List Nat) (t : Tool) : Bool :=
  allow.contains t.ns

def search (catalog : List Tool) (allow : List Nat) : List Tool :=
  catalog.filter (fun t => allowed allow t)

theorem filter_allowed (allow : List Nat) :
    ∀ catalog t, t ∈ search catalog allow → allowed allow t = true := by
  intro catalog t ht
  simp [search, List.mem_filter] at ht
  exact ht.2

/-- **RBAC Namespace Soundness.** Zero unauthorized tool leakage. -/
theorem rbac_sound
    (catalog : List Tool) (allow : List Nat) :
    ∀ t ∈ search catalog allow, t.ns ∈ allow := by
  intro t ht
  have h := filter_allowed allow catalog t ht
  -- `List.contains` is `elem`, true iff membership.
  simpa [allowed, List.contains_iff_mem] using h

end AgentToolSearch.Rbac
