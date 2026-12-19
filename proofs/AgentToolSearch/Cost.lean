/-!
General n-turn cache-cost model (division-free / doubled triangular sums).

Rates `w` (uncached write) and `r` (cached read). Anthropic-style
`write = 1.25×`, `read = 0.10×` is the instance `w = 25`, `r = 2`
(clearing denominator 20 of `25/20` and `2/20`).

`tailCost2 w r n H D S E` counts, doubled so that `n*(n-1)/2` never divides:

  * 1 write of the frozen header `H`
  * `n` writes of per-turn dialogue-plus-schema `D + S`
  * `n` search-hop overheads `E` (billed at the write rate)
  * `(n-1)` cached reads of `H`
  * `n*(n-1)/2` cached reads of `(D + S)`

`naiveCost2 w n Hn D` counts:

  * `n` uncached writes of the naive header `Hn`
  * `n*(n+1)/2` uncached writes of dialogue `D`
    (prefix invalidation re-writes every prior turn's dialogue)
-/

namespace AgentToolSearch.Cost

def tailCost2 (w r n H D S E : Nat) : Nat :=
  2 * w * H
    + 2 * w * n * D
    + 2 * w * n * S
    + 2 * w * n * E
    + 2 * r * (n - 1) * H
    + r * n * (n - 1) * D
    + r * n * (n - 1) * S

def naiveCost2 (w n Hn D : Nat) : Nat :=
  2 * w * n * Hn + w * n * (n + 1) * D

/-- Linear (in `n`) plus schema-reread overhead of the tail layout. -/
def tailOverhead2 (w r n H S E : Nat) : Nat :=
  2 * w * H + 2 * w * n * S + 2 * w * n * E
    + 2 * r * (n - 1) * H + r * n * (n - 1) * S

def anthropicWrite : Nat := 25
def anthropicRead : Nat := 2

/-- Spec-language 5-arg costs: Anthropic rates, no extra-hop token `E`. -/
def tailCost2Anthro (n H D S : Nat) : Nat :=
  tailCost2 anthropicWrite anthropicRead n H D S 0

def naiveCost2Anthro (n Hn D : Nat) : Nat :=
  naiveCost2 anthropicWrite n Hn D

theorem twice_plus_triangle (n : Nat) :
    2 * n + n * (n - 1) = n * (n + 1) := by
  cases n with
  | zero => rfl
  | succ k =>
    have hsub : Nat.succ k - 1 = k := Nat.succ_sub_succ_eq_sub k 0
    rw [hsub]
    -- 2(k+1) + (k+1)k = (k+1)(k+2)
    have hL : 2 * Nat.succ k + Nat.succ k * k = (2 + k) * Nat.succ k := by
      rw [Nat.mul_comm (Nat.succ k) k, Nat.succ_eq_add_one]
      exact (Nat.add_mul 2 k (k + 1)).symm
    have hR : (2 + k) * Nat.succ k = Nat.succ k * (Nat.succ k + 1) := by
      rw [Nat.succ_eq_add_one, Nat.add_comm 2 k, Nat.mul_comm, Nat.add_assoc]
    exact hL.trans hR

theorem weighted_dialogue_triangle (w n D : Nat) :
    2 * w * n * D + n * (n - 1) * w * D = w * n * (n + 1) * D := by
  have h := twice_plus_triangle n
  calc
    2 * w * n * D + n * (n - 1) * w * D
        = (2 * n) * (w * D) + (n * (n - 1)) * (w * D) := by
          simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
    _ = (2 * n + n * (n - 1)) * (w * D) := (Nat.add_mul (2 * n) (n * (n - 1)) (w * D)).symm
    _ = (n * (n + 1)) * (w * D) := by rw [h]
    _ = w * n * (n + 1) * D := by
          simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

private theorem add_right_cancel' {a b c : Nat} (h : a + c = b + c) : a = b :=
  Nat.add_right_cancel h

/-- Exact Nat identity (no truncated subtraction). -/
theorem tail_naive_decomp (w r n H Hn D S E : Nat) :
    tailCost2 w r n H D S E + n * (n - 1) * w * D + 2 * w * n * Hn
      = naiveCost2 w n Hn D + tailOverhead2 w r n H S E
          + n * (n - 1) * r * D := by
  have htri := weighted_dialogue_triangle w n D
  -- Unfold, then cancel the common (non-dialogue-write) summands.
  unfold tailCost2 naiveCost2 tailOverhead2
  -- Move `2 w n D + n(n-1) w D` to the triangle identity.
  calc
    2 * w * H + 2 * w * n * D + 2 * w * n * S + 2 * w * n * E
        + 2 * r * (n - 1) * H + r * n * (n - 1) * D + r * n * (n - 1) * S
        + n * (n - 1) * w * D + 2 * w * n * Hn
        = (2 * w * H + 2 * w * n * S + 2 * w * n * E + 2 * r * (n - 1) * H
            + r * n * (n - 1) * S + 2 * w * n * Hn + r * n * (n - 1) * D)
          + (2 * w * n * D + n * (n - 1) * w * D) := by
            simp [Nat.add_assoc, Nat.add_left_comm, Nat.add_comm]
    _ = (2 * w * H + 2 * w * n * S + 2 * w * n * E + 2 * r * (n - 1) * H
            + r * n * (n - 1) * S + 2 * w * n * Hn + r * n * (n - 1) * D)
          + w * n * (n + 1) * D := by
            rw [htri]
    _ = 2 * w * n * Hn + w * n * (n + 1) * D
          + (2 * w * H + 2 * w * n * S + 2 * w * n * E + 2 * r * (n - 1) * H
              + r * n * (n - 1) * S)
          + n * (n - 1) * r * D := by
            simp [Nat.add_assoc, Nat.add_left_comm, Nat.add_comm,
                  Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

theorem quadratic_cache_gap (w r n D : Nat) (hr : r ≤ w) :
    n * (n - 1) * (w - r) * D + n * (n - 1) * r * D
      = n * (n - 1) * w * D := by
  have hmul : (w - r) * D + r * D = w * D := by
    calc
      (w - r) * D + r * D = (w - r + r) * D := (Nat.add_mul (w - r) r D).symm
      _ = w * D := by rw [Nat.sub_add_cancel hr]
  calc
    n * (n - 1) * (w - r) * D + n * (n - 1) * r * D
        = n * (n - 1) * ((w - r) * D) + n * (n - 1) * (r * D) := by
          simp only [Nat.mul_assoc]
    _ = n * (n - 1) * ((w - r) * D + r * D) :=
          (Nat.mul_add (n * (n - 1)) ((w - r) * D) (r * D)).symm
    _ = n * (n - 1) * (w * D) := by rw [hmul]
    _ = n * (n - 1) * w * D := by simp only [Nat.mul_assoc]

theorem tail_naive_decomp_gap (w r n H Hn D S E : Nat) (hr : r ≤ w) :
    tailCost2 w r n H D S E + n * (n - 1) * (w - r) * D + 2 * w * n * Hn
      = naiveCost2 w n Hn D + tailOverhead2 w r n H S E := by
  have h := tail_naive_decomp w r n H Hn D S E
  have hg := quadratic_cache_gap w r n D hr
  apply add_right_cancel' (c := n * (n - 1) * r * D)
  calc
    tailCost2 w r n H D S E + n * (n - 1) * (w - r) * D + 2 * w * n * Hn
        + n * (n - 1) * r * D
        = tailCost2 w r n H D S E
            + (n * (n - 1) * (w - r) * D + n * (n - 1) * r * D)
            + 2 * w * n * Hn := by
              simp [Nat.add_assoc, Nat.add_left_comm, Nat.add_comm]
    _ = tailCost2 w r n H D S E + n * (n - 1) * w * D + 2 * w * n * Hn := by
          rw [hg]
    _ = naiveCost2 w n Hn D + tailOverhead2 w r n H S E
          + n * (n - 1) * r * D := h

/-- Algebraic decomposition: Tail is strictly cheaper iff the quadratic
    cache-savings term `(w - r) * D * n * (n - 1)` plus the naive-header
    writes beat the tail overhead. -/
theorem tail_cheaper_iff (w r n H Hn D S E : Nat) (hr : r ≤ w) :
    tailCost2 w r n H D S E < naiveCost2 w n Hn D ↔
      n * (n - 1) * (w - r) * D + 2 * w * n * Hn
        > tailOverhead2 w r n H S E := by
  have eq := tail_naive_decomp_gap w r n H Hn D S E hr
  constructor
  · intro hlt
    have hadd :=
      Nat.add_lt_add_right hlt (n * (n - 1) * (w - r) * D + 2 * w * n * Hn)
    have hassoc :
        tailCost2 w r n H D S E + (n * (n - 1) * (w - r) * D + 2 * w * n * Hn)
          = tailCost2 w r n H D S E + n * (n - 1) * (w - r) * D + 2 * w * n * Hn :=
      (Nat.add_assoc _ _ _).symm
    rw [hassoc, eq] at hadd
    exact Nat.lt_of_add_lt_add_left hadd
  · intro hgt
    have hadd := Nat.add_lt_add_left hgt (tailCost2 w r n H D S E)
    have hL :
        tailCost2 w r n H D S E + (n * (n - 1) * (w - r) * D + 2 * w * n * Hn)
          = tailCost2 w r n H D S E + n * (n - 1) * (w - r) * D + 2 * w * n * Hn :=
      (Nat.add_assoc _ _ _).symm
    rw [hL, eq] at hadd
    exact Nat.lt_of_add_lt_add_right hadd

/-- **General Break-Even Theorem.** For every `n ≥ 2` and every rate/size
    tuple with `r ≤ w`, the quadratic dialogue-cache gap `n(n-1)(w-r)D`
    beating the (linear + schema-reread) overhead is sufficient for
    TailInjected to beat Naive — independently of `Hn ≥ 0`. -/
theorem dialogue_cache_savings_general
    (w r n H Hn D S E : Nat) (_hn : 2 ≤ n) (hr : r ≤ w)
    (h : n * (n - 1) * (w - r) * D > tailOverhead2 w r n H S E) :
    tailCost2 w r n H D S E < naiveCost2 w n Hn D :=
  (tail_cheaper_iff w r n H Hn D S E hr).mpr
    (Nat.lt_of_lt_of_le h (Nat.le_add_right _ _))

/-- Horizon after which the quadratic gap dominates the linear overhead
    whenever the leading coefficient `Δ = (w-r)D - r S` is at least 1. -/
def dominanceHorizon (w r H S E : Nat) : Nat :=
  2 * w * H + 2 * w * S + 2 * w * E + 2 * r * H + 2

theorem linear_overhead_le
    (w r n H S E : Nat) (hn : 1 ≤ n) :
    2 * w * H + 2 * w * n * S + 2 * w * n * E + 2 * r * (n - 1) * H
      ≤ n * (2 * w * H + 2 * w * S + 2 * w * E + 2 * r * H) := by
  have hn1 : n - 1 ≤ n := Nat.sub_le n 1
  have hH : H ≤ n * H := Nat.le_mul_of_pos_left H hn
  have h1 : 2 * w * H ≤ n * (2 * w * H) := by
    simpa [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] using
      Nat.mul_le_mul_left (2 * w) hH
  have h2 : 2 * w * n * S = n * (2 * w * S) := by
    simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  have h3 : 2 * w * n * E = n * (2 * w * E) := by
    simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  have h4 : 2 * r * (n - 1) * H ≤ n * (2 * r * H) := by
    have := Nat.mul_le_mul_left (2 * r * H) hn1
    simpa [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] using this
  have hsum :=
    Nat.add_le_add h1 (Nat.add_le_add (Nat.le_of_eq h2)
      (Nat.add_le_add (Nat.le_of_eq h3) h4))
  simp [Nat.mul_add, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] at hsum ⊢
  exact hsum

/-- **Asymptotic tail dominance.** Tail also rereads injected schemas `S` at
    rate `r`, so the true leading-coefficient test is `r S < (w - r) D`,
    not merely `r < w`. -/
theorem asymptotic_tail_dominance
    (w r H Hn D S E : Nat) (hr : r < w)
    (hcoeff : r * S < (w - r) * D) :
    ∃ N₀, ∀ n, N₀ ≤ n → tailCost2 w r n H D S E < naiveCost2 w n Hn D := by
  have hrle : r ≤ w := Nat.le_of_lt hr
  let Δ := (w - r) * D - r * S
  have hΔ : 1 ≤ Δ := Nat.succ_le_of_lt (Nat.sub_pos_of_lt hcoeff)
  let N₀ := dominanceHorizon w r H S E
  refine ⟨N₀, ?_⟩
  intro n hnN
  have hn1 : 1 ≤ n := by
    simp only [N₀, dominanceHorizon] at hnN
    exact Nat.le_trans (by decide : 1 ≤ 2) (Nat.le_trans (Nat.le_add_left 2 _) hnN)
  have hsplit :
      n * (n - 1) * (w - r) * D
        = n * (n - 1) * Δ + n * (n - 1) * (r * S) := by
    have : Δ + r * S = (w - r) * D := Nat.sub_add_cancel (Nat.le_of_lt hcoeff)
    calc
      n * (n - 1) * (w - r) * D
          = n * (n - 1) * ((w - r) * D) := by simp only [Nat.mul_assoc]
      _ = n * (n - 1) * (Δ + r * S) := by rw [this]
      _ = n * (n - 1) * Δ + n * (n - 1) * (r * S) := Nat.mul_add _ _ _
  have hrs : n * (n - 1) * (r * S) = r * n * (n - 1) * S := by
    simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  have hlin := linear_overhead_le w r n H S E hn1
  have hnm : N₀ - 1 ≤ n - 1 := Nat.sub_le_sub_right hnN 1
  have hN0 : N₀ - 1 = 2 * w * H + 2 * w * S + 2 * w * E + 2 * r * H + 1 := by
    simp only [N₀, dominanceHorizon]
    have : 2 * w * H + 2 * w * S + 2 * w * E + 2 * r * H + 2 - 1
        = 2 * w * H + 2 * w * S + 2 * w * E + 2 * r * H + 1 := by
      exact Nat.add_sub_cancel _ 1
    exact this
  have hge : n * (N₀ - 1) ≤ n * (n - 1) := Nat.mul_le_mul_left n hnm
  have hΔmul : n * (n - 1) ≤ n * (n - 1) * Δ := by
    have := Nat.mul_le_mul_left (n * (n - 1)) hΔ
    simpa [Nat.mul_one, Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using this
  have npos : 0 < n := Nat.lt_of_lt_of_le (by decide : 0 < 1) hn1
  have hbound :
      n * (N₀ - 1) = n * (2 * w * H + 2 * w * S + 2 * w * E + 2 * r * H) + n := by
    rw [hN0, Nat.mul_add, Nat.mul_one]
  have hltBound :
      n * (2 * w * H + 2 * w * S + 2 * w * E + 2 * r * H) < n * (N₀ - 1) := by
    rw [hbound]
    exact Nat.lt_add_of_pos_right npos
  have hstrict :
      n * (2 * w * H + 2 * w * S + 2 * w * E + 2 * r * H)
        < n * (n - 1) * Δ :=
    Nat.lt_of_lt_of_le hltBound (Nat.le_trans hge hΔmul)
  have hcore :
      2 * w * H + 2 * w * n * S + 2 * w * n * E + 2 * r * (n - 1) * H
        < n * (n - 1) * Δ :=
    Nat.lt_of_le_of_lt hlin hstrict
  have hgoal :
      n * (n - 1) * (w - r) * D + 2 * w * n * Hn
        > tailOverhead2 w r n H S E := by
    have hstep :
        2 * w * H + 2 * w * n * S + 2 * w * n * E + 2 * r * (n - 1) * H
            + n * (n - 1) * (r * S)
          < n * (n - 1) * Δ + n * (n - 1) * (r * S) :=
      Nat.add_lt_add_right hcore _
    have hle := Nat.le_add_right
      (n * (n - 1) * Δ + n * (n - 1) * (r * S)) (2 * w * n * Hn)
    have hstep' := Nat.lt_of_lt_of_le hstep hle
    -- rewrite both sides into the iff form
    simp [tailOverhead2, hsplit, hrs, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] at hstep' ⊢
    exact hstep'
  exact (tail_cheaper_iff w r n H Hn D S E hrle).mpr hgoal

theorem zeroDialogue_general_naive_wins
    (w r n H S E : Nat) (_hn : 1 ≤ n) (hH : H ≤ S + E) :
    naiveCost2 w n H 0 ≤ tailCost2 w r n H 0 S E := by
  have hlin : 2 * w * n * H ≤ 2 * w * n * S + 2 * w * n * E := by
    simpa [Nat.mul_add] using Nat.mul_le_mul_left (2 * w * n) hH
  have hrest :
      2 * w * n * S + 2 * w * n * E
        ≤ 2 * w * H + 2 * w * n * S + 2 * w * n * E
            + 2 * r * (n - 1) * H + r * n * (n - 1) * S := by
    have h1 := Nat.le_add_left (2 * w * n * S + 2 * w * n * E) (2 * w * H)
    have h2 := Nat.le_add_right
      (2 * w * H + (2 * w * n * S + 2 * w * n * E))
      (2 * r * (n - 1) * H + r * n * (n - 1) * S)
    exact Nat.le_trans h1 (by
      simp only [Nat.add_assoc] at h2 ⊢
      exact h2)
  have hsum := Nat.le_trans hlin hrest
  simp [naiveCost2, tailCost2, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm,
        Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] at hsum ⊢
  exact hsum

theorem anthropic_break_even_coeff (D S : Nat) :
    anthropicRead * S < (anthropicWrite - anthropicRead) * D ↔ 2 * S < 23 * D := by
  simp [anthropicWrite, anthropicRead]

theorem anthropic_rates_lt : anthropicRead < anthropicWrite := by
  simp [anthropicWrite, anthropicRead]

theorem anthropic_asymptotic_dominance
    (H Hn D S E : Nat) (h : 2 * S < 23 * D) :
    ∃ N₀, ∀ n, N₀ ≤ n →
      tailCost2 anthropicWrite anthropicRead n H D S E
        < naiveCost2 anthropicWrite n Hn D :=
  asymptotic_tail_dominance anthropicWrite anthropicRead H Hn D S E
    anthropic_rates_lt ((anthropic_break_even_coeff D S).mpr h)

/-- 2-turn, 0-dialogue, `H ≤ S` (search hop absorbed in `S` when `E = 0`). -/
theorem zeroDialogue_searchHop_naive_wins (H S : Nat) (hS : H ≤ S) :
    naiveCost2Anthro 2 H 0 ≤ tailCost2Anthro 2 H 0 S :=
  zeroDialogue_general_naive_wins anthropicWrite anthropicRead 2 H S 0
    (by decide : 1 ≤ 2) (by simp [hS])

end AgentToolSearch.Cost
