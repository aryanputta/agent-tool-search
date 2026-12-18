/-!
BM25F term-score core (exact rational form) plus abstention and ranking.

  score = idf · (tf · (k₁+1)) / (tf + norm)    with k₁ = 6/5, k₁+1 = 11/5

  scoreNum = idf * tf * 11
  scoreDen = 5 * (tf + norm)
-/

namespace AgentToolSearch.Scoring

def scoreNum (idf tf : Nat) : Nat := idf * tf * 11
def scoreDen (tf norm : Nat) : Nat := 5 * (tf + norm)

def scoreLE (idf tf1 tf2 norm : Nat) : Prop :=
  scoreNum idf tf1 * scoreDen tf2 norm ≤ scoreNum idf tf2 * scoreDen tf1 norm

def scoreLT (idf tf1 tf2 norm : Nat) : Prop :=
  scoreNum idf tf1 * scoreDen tf2 norm < scoreNum idf tf2 * scoreDen tf1 norm

theorem termScore_nonneg (idf tf norm : Nat) (hn : 0 < norm) :
    0 ≤ scoreNum idf tf ∧ 0 < scoreDen tf norm := by
  refine ⟨Nat.zero_le _, ?_⟩
  have : 0 < tf + norm := Nat.add_pos_right tf hn
  exact Nat.mul_pos (by decide : (0 : Nat) < 5) this

private theorem tf_cross (tf1 tf2 norm : Nat) (h : tf1 ≤ tf2) :
    tf1 * (tf2 + norm) ≤ tf2 * (tf1 + norm) := by
  have : tf1 * tf2 + tf1 * norm ≤ tf2 * tf1 + tf2 * norm := by
    rw [Nat.mul_comm tf2 tf1]
    exact Nat.add_le_add_left (Nat.mul_le_mul_right norm h) _
  simpa [Nat.mul_add] using this

theorem termScore_mono_tf
    (idf tf1 tf2 norm : Nat) (h : tf1 ≤ tf2) :
    scoreLE idf tf1 tf2 norm := by
  unfold scoreLE scoreNum scoreDen
  have h1 := tf_cross tf1 tf2 norm h
  have :
      (idf * 11 * 5) * (tf1 * (tf2 + norm)) ≤
      (idf * 11 * 5) * (tf2 * (tf1 + norm)) :=
    Nat.mul_le_mul_left (idf * 11 * 5) h1
  simpa [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] using this

theorem termScore_strict_tf
    (idf tf1 tf2 norm : Nat)
    (hi : 0 < idf) (ht : tf1 < tf2) (hn : 0 < norm) :
    scoreLT idf tf1 tf2 norm := by
  unfold scoreLT scoreNum scoreDen
  have h1 : tf1 * (tf2 + norm) < tf2 * (tf1 + norm) := by
    have : tf1 * tf2 + tf1 * norm < tf2 * tf1 + tf2 * norm := by
      rw [Nat.mul_comm tf2 tf1]
      exact Nat.add_lt_add_left (Nat.mul_lt_mul_of_pos_right ht hn) _
    simpa [Nat.mul_add] using this
  have pos : 0 < idf * 11 * 5 :=
    Nat.mul_pos (Nat.mul_pos hi (by decide : (0 : Nat) < 11)) (by decide : (0 : Nat) < 5)
  have :
      (idf * 11 * 5) * (tf1 * (tf2 + norm)) <
      (idf * 11 * 5) * (tf2 * (tf1 + norm)) :=
    Nat.mul_lt_mul_of_pos_left h1 pos
  simpa [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] using this

abbrev Hit := Nat × Nat

def maxScore : List Hit → Nat
  | [] => 0
  | x :: xs => Nat.max x.2 (maxScore xs)

theorem maxScore_lt_of_all (θ : Nat) :
    ∀ hits, (∀ x ∈ hits, x.2 < θ) → hits = [] ∨ maxScore hits < θ
  | [], _ => Or.inl rfl
  | x :: xs, h => by
    have hx : x.2 < θ := h x (List.mem_cons_self x xs)
    have hxs : ∀ y ∈ xs, y.2 < θ := fun y hy => h y (List.mem_cons_of_mem x hy)
    match maxScore_lt_of_all θ xs hxs with
    | Or.inl heq =>
      subst heq
      refine Or.inr ?_
      simp [maxScore, hx]
    | Or.inr hmax =>
      refine Or.inr ?_
      simp only [maxScore]
      cases Nat.lt_or_ge x.2 (maxScore xs) with
      | inl hlt =>
        have : Nat.max x.2 (maxScore xs) = maxScore xs := Nat.max_eq_right (Nat.le_of_lt hlt)
        simpa [this] using hmax
      | inr hge =>
        have : Nat.max x.2 (maxScore xs) = x.2 := Nat.max_eq_left hge
        simpa [this] using hx

def retrieve (hits : List Hit) (θ : Nat) : List Hit :=
  if hits = [] then []
  else if maxScore hits < θ then []
  else hits

theorem abstain_empty (θ : Nat) : retrieve [] θ = [] := rfl

theorem abstain_below_threshold
    (hits : List Hit) (θ : Nat) (h : ∀ x ∈ hits, x.2 < θ) :
    retrieve hits θ = [] := by
  unfold retrieve
  by_cases he : hits = []
  · simp [he]
  · simp [he]
    match maxScore_lt_of_all θ hits h with
    | Or.inl h0 => exact (he h0).elim
    | Or.inr hmax => simp [hmax]

def better (a b : Hit) : Bool :=
  decide (b.2 < a.2) || decide (a.2 = b.2 ∧ a.1 < b.1)

theorem better_irrefl (a : Hit) : better a a = false := by
  simp [better]

theorem better_total (a b : Hit) :
    a = b ∨ better a b = true ∨ better b a = true := by
  rcases a with ⟨ia, sa⟩
  rcases b with ⟨ib, sb⟩
  simp [better]
  rcases Nat.lt_trichotomy sa sb with h | h | h
  · exact Or.inr (Or.inr (Or.inl h))
  · rcases Nat.lt_trichotomy ia ib with h1 | h1 | h1
    · exact Or.inr (Or.inl (Or.inr ⟨h, h1⟩))
    · subst h; subst h1; exact Or.inl ⟨rfl, rfl⟩
    · exact Or.inr (Or.inr (Or.inr ⟨Eq.symm h, h1⟩))
  · exact Or.inr (Or.inl (Or.inl h))

def insertSorted (x : Hit) : List Hit → List Hit
  | [] => [x]
  | y :: ys => if better x y then x :: y :: ys else y :: insertSorted x ys

def rank : List Hit → List Hit
  | [] => []
  | x :: xs => insertSorted x (rank xs)

/-- Canonical ranking is a function of the hit list, hence unique. -/
theorem canonical_rank_unique (xs ys zs : List Hit)
    (hy : ys = rank xs) (hz : zs = rank xs) : ys = zs :=
  hy.trans hz.symm

theorem ranking_total_order (a b : Hit) :
    a = b ∨ better a b = true ∨ better b a = true :=
  better_total a b

def rankIds (xs : List Hit) : List Nat := (rank xs).map (·.1)

end AgentToolSearch.Scoring
