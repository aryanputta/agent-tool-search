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

theorem better_iff (a b : Hit) :
    better a b = true ↔ b.2 < a.2 ∨ (a.2 = b.2 ∧ a.1 < b.1) := by
  simp [better]

theorem better_asymm (a b : Hit) (h : better a b = true) :
    better b a = false := by
  rcases a with ⟨ia, sa⟩
  rcases b with ⟨ib, sb⟩
  simp [better] at h ⊢
  rcases h with h | ⟨hs, hid⟩
  · omega
  · omega

theorem better_trans (a b c : Hit)
    (hab : better a b = true) (hbc : better b c = true) :
    better a c = true := by
  rcases a with ⟨ia, sa⟩
  rcases b with ⟨ib, sb⟩
  rcases c with ⟨ic, sc⟩
  simp [better] at hab hbc ⊢
  rcases hab with hsa | ⟨hsa, hia⟩
  · rcases hbc with hsb | ⟨hsb, _⟩
    · exact Or.inl (Nat.lt_trans hsb hsa)
    · subst hsb; exact Or.inl hsa
  · subst hsa
    rcases hbc with hsb | ⟨hsb, hib⟩
    · exact Or.inl hsb
    · subst hsb; exact Or.inr ⟨rfl, Nat.lt_trans hia hib⟩

def insertSorted (x : Hit) : List Hit → List Hit
  | [] => [x]
  | y :: ys => if better x y then x :: y :: ys else y :: insertSorted x ys

def rank : List Hit → List Hit
  | [] => []
  | x :: xs => insertSorted x (rank xs)

def Sorted (rel : Hit → Hit → Bool) : List Hit → Prop
  | [] => True
  | [_] => True
  | a :: b :: rest => rel a b = true ∧ Sorted rel (b :: rest)

def Distinct : List Hit → Prop
  | [] => True
  | x :: xs => x ∉ xs ∧ Distinct xs

theorem sorted_nil (rel : Hit → Hit → Bool) : Sorted rel [] := trivial

theorem sorted_singleton (rel : Hit → Hit → Bool) (x : Hit) : Sorted rel [x] := trivial

theorem sorted_cons_cons {rel : Hit → Hit → Bool} {a b : Hit} {rest : List Hit} :
    Sorted rel (a :: b :: rest) ↔ rel a b = true ∧ Sorted rel (b :: rest) :=
  Iff.rfl

theorem sorted_head_better {rel : Hit → Hit → Bool}
    (hrel : ∀ x y z, rel x y = true → rel y z = true → rel x z = true) :
    ∀ (a : Hit) (xs : List Hit), Sorted rel (a :: xs) → ∀ z ∈ xs, rel a z = true
  | _, [], _, _z, hz => by cases hz
  | a, b :: rest, hs, z, hz => by
    have ⟨hab, hrest⟩ := (sorted_cons_cons (rel := rel)).mp hs
    cases hz with
    | head => exact hab
    | tail _ hz' =>
      have hbz : rel b z = true := sorted_head_better hrel b rest hrest z hz'
      exact hrel a b z hab hbz

theorem mem_insertSorted (x y : Hit) :
    ∀ ys, y ∈ insertSorted x ys ↔ y = x ∨ y ∈ ys
  | [] => by simp [insertSorted]
  | z :: zs => by
    by_cases hb : better x z = true
    · simp [insertSorted, hb, List.mem_cons]
    · simp [insertSorted, hb, List.mem_cons, mem_insertSorted x y zs]
      constructor
      · intro h
        rcases h with h | h | h
        · exact Or.inr (Or.inl h)
        · exact Or.inl h
        · exact Or.inr (Or.inr h)
      · intro h
        rcases h with h | h | h
        · exact Or.inr (Or.inl h)
        · exact Or.inl h
        · exact Or.inr (Or.inr h)

theorem length_insertSorted (x : Hit) :
    ∀ ys, (insertSorted x ys).length = ys.length + 1
  | [] => by simp [insertSorted]
  | y :: ys => by
    by_cases hb : better x y = true
    · simp [insertSorted, hb, Nat.add_comm, Nat.add_left_comm, Nat.add_assoc]
    · simp [insertSorted, hb, length_insertSorted x ys,
        Nat.add_comm, Nat.add_left_comm, Nat.add_assoc]

theorem insertSorted_ne_nil (x : Hit) (ys : List Hit) : insertSorted x ys ≠ [] := by
  intro h
  have := congrArg List.length h
  simp [length_insertSorted] at this

theorem rank_mem_iff (x : Hit) :
    ∀ xs, x ∈ rank xs ↔ x ∈ xs
  | [] => by simp [rank]
  | y :: ys => by
    simp [rank, mem_insertSorted, rank_mem_iff x ys, List.mem_cons, or_comm]

theorem rank_length : ∀ xs : List Hit, (rank xs).length = xs.length
  | [] => by simp [rank]
  | x :: xs => by simp [rank, length_insertSorted, rank_length xs]

theorem distinct_not_mem {x : Hit} {xs : List Hit} (h : Distinct (x :: xs)) : x ∉ xs :=
  h.1

theorem distinct_tail {x : Hit} {xs : List Hit} (h : Distinct (x :: xs)) : Distinct xs :=
  h.2

theorem insertSorted_sorted (x : Hit) :
    ∀ ys, Sorted better ys → x ∉ ys → Sorted better (insertSorted x ys)
  | [], _, _ => trivial
  | y :: ys, hs, hx => by
    have hne : x ≠ y := fun he => hx (he ▸ List.mem_cons_self y ys)
    by_cases hxy : better x y = true
    · -- x is strictly better than y, so it is the new head
      cases ys with
      | nil =>
        simp [insertSorted, hxy, Sorted]
      | cons z zs =>
        simp [insertSorted, hxy]
        exact And.intro hxy hs
    · -- y stays first; `better y x` by trichotomy and `x ≠ y`
      have hyx : better y x = true := by
        rcases better_total x y with h | h | h
        · exact (hne h).elim
        · simp [h] at hxy
        · exact h
      have hxys : x ∉ ys := fun hin => hx (List.mem_cons_of_mem y hin)
      have hys : Sorted better ys := by
        cases ys with
        | nil => trivial
        | cons _ _ => exact ((sorted_cons_cons (rel := better)).mp hs).2
      have ih := insertSorted_sorted x ys hys hxys
      cases ys with
      | nil =>
        simp [insertSorted, hxy, Sorted, hyx]
      | cons z zs =>
        have hunfold : insertSorted x (y :: z :: zs) = y :: insertSorted x (z :: zs) := by
          simp [insertSorted, hxy]
        rw [hunfold]
        by_cases hxz : better x z = true
        · have him : insertSorted x (z :: zs) = x :: z :: zs := by
            simp [insertSorted, hxz]
          rw [him]
          refine And.intro hyx ?_
          simpa [him] using ih
        · have him : insertSorted x (z :: zs) = z :: insertSorted x zs := by
            simp [insertSorted, hxz]
          rw [him]
          refine And.intro ((sorted_cons_cons (rel := better)).mp hs).1 ?_
          simpa [him] using ih

theorem rank_sorted : ∀ xs, Distinct xs → Sorted better (rank xs)
  | [], _ => trivial
  | x :: xs, h => by
    have hs := rank_sorted xs h.2
    have hx : x ∉ rank xs := fun hx => h.1 ((rank_mem_iff x xs).mp hx)
    exact insertSorted_sorted x (rank xs) hs hx

theorem sorted_distinct (rel : Hit → Hit → Bool)
    (hirrefl : ∀ a, rel a a = false)
    (htrans : ∀ x y z, rel x y = true → rel y z = true → rel x z = true) :
    ∀ xs, Sorted rel xs → Distinct xs
  | [], _ => trivial
  | [_], _ => by simp [Distinct]
  | a :: b :: rest, hs => by
    have ⟨hab, hrest⟩ := (sorted_cons_cons (rel := rel)).mp hs
    have ih := sorted_distinct rel hirrefl htrans (b :: rest) hrest
    refine And.intro ?_ ih
    intro ha
    have : rel a a = true :=
      sorted_head_better htrans a (b :: rest) hs a ha
    simp [hirrefl a] at this

/-- Two strictly `better`-sorted lists with the same elements are equal.
    A real uniqueness theorem: a strict total order has at most one sorted
    permutation. -/
theorem sorted_unique_of_same_elements :
    ∀ (ys zs : List Hit),
      Sorted better ys → Sorted better zs →
      (∀ x, x ∈ ys ↔ x ∈ zs) → ys = zs
  | [], [], _, _, _ => rfl
  | [], z :: zs, _, _, he => by
    have : z ∈ [] := (he z).mpr (List.mem_cons_self z zs)
    cases this
  | y :: ys, [], _, _, he => by
    have : y ∈ [] := (he y).mp (List.mem_cons_self y ys)
    cases this
  | y :: ys, z :: zs, hy, hz, he => by
    have hdy :=
      sorted_distinct better better_irrefl better_trans (y :: ys) hy
    have hdz :=
      sorted_distinct better better_irrefl better_trans (z :: zs) hz
    have hyz : y = z := by
      have yin : y ∈ z :: zs := (he y).mp (List.mem_cons_self y ys)
      have zin : z ∈ y :: ys := (he z).mpr (List.mem_cons_self z zs)
      cases yin with
      | head => rfl
      | tail _ hyin =>
        cases zin with
        | head => rfl
        | tail _ hzin =>
          have hyz' : better y z = true :=
            sorted_head_better better_trans y ys hy z hzin
          have hzy' : better z y = true :=
            sorted_head_better better_trans z zs hz y hyin
          have := better_asymm y z hyz'
          simp [this] at hzy'
    subst hyz
    have he' : ∀ x, x ∈ ys ↔ x ∈ zs := by
      intro x
      constructor
      · intro hx
        have : x ∈ y :: zs := (he x).mp (List.mem_cons_of_mem y hx)
        cases this with
        | head => exact (hdy.1 hx).elim
        | tail _ hx' => exact hx'
      · intro hx
        have : x ∈ y :: ys := (he x).mpr (List.mem_cons_of_mem y hx)
        cases this with
        | head => exact (hdz.1 hx).elim
        | tail _ hx' => exact hx'
    have hys : Sorted better ys := by
      cases ys with
      | nil => trivial
      | cons _ _ => exact hy.2
    have hzs : Sorted better zs := by
      cases zs with
      | nil => trivial
      | cons _ _ => exact hz.2
    have := sorted_unique_of_same_elements ys zs hys hzs he'
    simp [this]

/-- Canonical ranking is the unique `better`-sorted permutation of a
    duplicate-free hit list. -/
theorem canonical_rank_unique (xs ys zs : List Hit)
    (hy : Sorted better ys) (hz : Sorted better zs)
    (hey : ∀ x, x ∈ ys ↔ x ∈ xs) (hez : ∀ x, x ∈ zs ↔ x ∈ xs) :
    ys = zs := by
  apply sorted_unique_of_same_elements ys zs hy hz
  intro x
  exact (hey x).trans (hez x).symm

theorem ranking_total_order (a b : Hit) :
    a = b ∨ better a b = true ∨ better b a = true :=
  better_total a b

/-- Block-Max WAND exactness: a block whose every document score is `≤ U`
    with `U < τ` cannot contain a true top-`k` document of score `≥ τ`.
    Skipping the block is therefore sound. -/
theorem wand_block_prune_sound
    (block : List Hit) (U τ : Nat)
    (hU : ∀ d ∈ block, d.2 ≤ U) (hτ : U < τ) :
    (∀ d ∈ block, d.2 < τ) ∧ ∀ d, τ ≤ d.2 → d ∉ block := by
  constructor
  · intro d hd
    exact Nat.lt_of_le_of_lt (hU d hd) hτ
  · intro d hd hmem
    exact Nat.lt_le_asymm (Nat.lt_of_le_of_lt (hU d hmem) hτ) hd

def rankIds (xs : List Hit) : List Nat := (rank xs).map (·.1)

end AgentToolSearch.Scoring
