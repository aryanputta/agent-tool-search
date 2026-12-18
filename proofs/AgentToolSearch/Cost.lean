/-!
Closed-form cache-cost dominance boundary.

Anthropic-style rates `write = 5/4`, `read = 1/10`. Clearing the denominator 20:

  scaledCost W R = 25 * W + 2 * R

Doubled costs (no division):

  tailCost2 n H D S  = 50*(H + n*(D+S)) + 2*(n-1)*H + n*(n-1)*(D+S)
  naiveCost2 n Hn D  = 50*n*Hn + 25*D*n*(n+1)
-/

namespace AgentToolSearch.Cost

def scaledCost (W R : Nat) : Nat := 25 * W + 2 * R

def tailWrite (n H D S : Nat) : Nat := H + n * (D + S)

def tailRead (n H D S : Nat) : Nat :=
  (n - 1) * H + (D + S) * n * (n - 1) / 2

def naiveWrite (n Hn D : Nat) : Nat := n * Hn + D * n * (n + 1) / 2

def tailCost (n H D S : Nat) : Nat := scaledCost (tailWrite n H D S) (tailRead n H D S)
def naiveCost (n Hn D : Nat) : Nat := scaledCost (naiveWrite n Hn D) 0

def tailCost2 (n H D S : Nat) : Nat :=
  50 * (H + n * (D + S)) + 2 * (n - 1) * H + (D + S) * n * (n - 1)

def naiveCost2 (n Hn D : Nat) : Nat :=
  50 * n * Hn + 25 * D * n * (n + 1)

def tailStrictlyCheaper (n H D S Hn : Nat) : Prop :=
  tailCost2 n H D S < naiveCost2 n Hn D

theorem tail_cheaper_iff (n H D S Hn : Nat) :
    tailStrictlyCheaper n H D S Hn ↔
      tailCost2 n H D S < naiveCost2 n Hn D :=
  Iff.rfl

theorem zeroDialogue_twoTurn_tail (H S : Nat) :
    tailCost2 2 H 0 S = 52 * H + 102 * S := by
  simp [tailCost2]
  omega

theorem zeroDialogue_twoTurn_naive (H : Nat) :
    naiveCost2 2 H 0 = 100 * H := by
  simp [naiveCost2]

/-- Converse regime: 0-dialogue short chat. Search-hop ≥ header ⇒ Naive cheaper. -/
theorem zeroDialogue_searchHop_naive_wins (H S : Nat) (hS : H ≤ S) :
    naiveCost2 2 H 0 ≤ tailCost2 2 H 0 S := by
  rw [zeroDialogue_twoTurn_naive, zeroDialogue_twoTurn_tail]
  have : 102 * H ≤ 102 * S := Nat.mul_le_mul_left 102 hS
  omega

theorem threeTurn_tail (H D : Nat) :
    tailCost2 3 H D H = 210 * H + 156 * D := by
  simp [tailCost2]
  omega

theorem threeTurn_naive (H D : Nat) :
    naiveCost2 3 H D = 150 * H + 300 * D := by
  simp [naiveCost2]
  omega

/-- Forward regime: `n = 3`, `S = H = Hn`. Tail wins once `5 H < 12 D`. -/
theorem dialogue_tail_wins (H D : Nat) (h : 5 * H < 12 * D) :
    tailCost2 3 H D H < naiveCost2 3 H D := by
  rw [threeTurn_tail, threeTurn_naive]
  have hmul : 12 * (5 * H) < 12 * (12 * D) :=
    Nat.mul_lt_mul_of_pos_left h (by decide : (0 : Nat) < 12)
  rw [← Nat.mul_assoc, ← Nat.mul_assoc] at hmul
  omega

end AgentToolSearch.Cost
