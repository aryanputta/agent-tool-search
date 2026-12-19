/-!
KV prefix-cache layout theorems.
-/

namespace AgentToolSearch.PrefixCache

abbrev Tok := Nat
abbrev Prompt := List Tok

theorem append_eq_left {α : Type} (xs ys : List α) :
    xs ++ ys = xs ↔ ys = [] := by
  induction xs with
  | nil => simp
  | cons _ xs ih =>
    constructor
    · intro h
      apply ih.mp
      injection h
    · intro h
      subst h
      simp

theorem append_left_cancel {α : Type} :
    ∀ (a b c : List α), a ++ b = a ++ c → b = c
  | [], _, _, h => h
  | _ :: xs, b, c, h =>
    append_left_cancel xs b c (by injection h)

theorem cons_inj_left {α : Type} {x y : α} {xs ys : List α}
    (h : x :: xs = y :: ys) : x = y := by
  injection h

def tailNext (prev suffix : Prompt) : Prompt := prev ++ suffix

/-- **KV Prefix-Cache Monotonicity (`TailInjectedDeferred`).** -/
theorem TailInjectedDeferred (prev suffix : Prompt) :
    prev <+: tailNext prev suffix :=
  ⟨suffix, rfl⟩

theorem TailInjectedDeferred_strict
    (prev suffix : Prompt) (_hprev : prev ≠ []) (hsuf : suffix ≠ []) :
    prev <+: tailNext prev suffix ∧ prev ≠ tailNext prev suffix := by
  refine ⟨TailInjectedDeferred prev suffix, ?_⟩
  intro heq
  have : suffix = [] := (append_eq_left prev suffix).mp (Eq.symm heq)
  exact hsuf this

def scanTail : Prompt → List Prompt → List Prompt
  | p, [] => [p]
  | p, s :: ss => p :: scanTail (p ++ s) ss

def consecutivePrefix : List Prompt → Prop
  | [] => True
  | [_] => True
  | a :: b :: rest => a <+: b ∧ consecutivePrefix (b :: rest)

theorem scanTail_chain (p : Prompt) : ∀ ss, consecutivePrefix (scanTail p ss)
  | [] => by simp [scanTail, consecutivePrefix]
  | [s] => And.intro (TailInjectedDeferred p s) trivial
  | s :: s2 :: rest =>
    And.intro (TailInjectedDeferred p s) (scanTail_chain (p ++ s) (s2 :: rest))

theorem tailInjected_nonempty_prior
    (prev suffix : Prompt) (_hprev : prev ≠ []) :
    prev <+: tailNext prev suffix :=
  TailInjectedDeferred prev suffix

/-- **Prefix-Shift Invalidation (`TopHeaderAppend`).** -/
theorem TopHeaderAppend {α : Type}
    (sys tools : List α) (d0 ins0 : α) (drest insrest extra : List α)
    (h : ins0 ≠ d0) :
    ¬ (sys ++ tools ++ (d0 :: drest)) <+:
        (sys ++ tools ++ (ins0 :: insrest) ++ (d0 :: drest) ++ extra) := by
  rintro ⟨t, ht⟩
  have step : (sys ++ tools) ++ (d0 :: drest ++ t) =
              (sys ++ tools) ++ (ins0 :: (insrest ++ (d0 :: drest ++ extra))) := by
    simp [List.append_assoc] at ht ⊢
    exact ht
  have drop := append_left_cancel (sys ++ tools) _ _ step
  have eqc : d0 :: (drest ++ t) = ins0 :: (insrest ++ (d0 :: drest ++ extra)) := by
    simp [List.append_assoc] at drop ⊢
    exact drop
  exact h (Eq.symm (cons_inj_left eqc))

/-- **Prefix-Shift Invalidation (`NaiveActiveSet`).** -/
theorem NaiveActiveSet {α : Type}
    (sys : List α) (t0 t0' : α) (trest trest' dialogue extra : List α)
    (hne : t0 ≠ t0') :
    ¬ (sys ++ (t0 :: trest) ++ dialogue) <+:
        (sys ++ (t0' :: trest') ++ dialogue ++ extra) := by
  rintro ⟨s, hs⟩
  have step : sys ++ (t0 :: (trest ++ dialogue ++ s)) =
              sys ++ (t0' :: (trest' ++ dialogue ++ extra)) := by
    simp [List.append_assoc] at hs ⊢
    exact hs
  have drop := append_left_cancel sys _ _ step
  have eqc : t0 :: (trest ++ dialogue ++ s) = t0' :: (trest' ++ dialogue ++ extra) := by
    simp [List.append_assoc] at drop ⊢
    exact drop
  exact hne (cons_inj_left eqc)

/-! Exact KV-cache hit length: longest common prefix in tokens. -/

def lcpLen {α : Type} [BEq α] : List α → List α → Nat
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => if x == y then lcpLen xs ys + 1 else 0

theorem lcpLen_nil_left {α : Type} [BEq α] (ys : List α) :
    lcpLen ([] : List α) ys = 0 := by
  cases ys <;> simp [lcpLen]

theorem lcpLen_nil_right {α : Type} [BEq α] (xs : List α) :
    lcpLen xs ([] : List α) = 0 := by
  cases xs <;> simp [lcpLen]

theorem lcpLen_cons_eq {α : Type} [BEq α] [LawfulBEq α]
    (x : α) (xs ys : List α) :
    lcpLen (x :: xs) (x :: ys) = lcpLen xs ys + 1 := by
  simp [lcpLen]

theorem lcpLen_cons_ne {α : Type} [BEq α] [LawfulBEq α]
    (x y : α) (xs ys : List α) (h : x ≠ y) :
    lcpLen (x :: xs) (y :: ys) = 0 := by
  simp [lcpLen, h]

theorem lcpLen_append_left {α : Type} [BEq α] [LawfulBEq α] :
    ∀ (a b c : List α), lcpLen (a ++ b) (a ++ c) = a.length + lcpLen b c
  | [], b, c => by simp [lcpLen]
  | x :: xs, b, c => by
    simp [lcpLen, lcpLen_append_left xs b c, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

/-- Tail-injected next prompt shares **every** prior token: 100% KV prefix hit. -/
theorem lcpLen_tailInjected {α : Type} [BEq α] [LawfulBEq α]
    (prev suffix : List α) :
    lcpLen prev (prev ++ suffix) = prev.length := by
  have h := lcpLen_append_left prev [] suffix
  simp [lcpLen_nil_left] at h
  exact h

/-- Splicing a new tool *before* dialogue: **0** dialogue tokens survive in the
    KV cache (LCP stops at `sys ++ tools`). -/
theorem lcpLen_topHeaderAppend {α : Type} [BEq α] [LawfulBEq α]
    (sys tools : List α) (d0 ins0 : α) (drest insrest extra : List α)
    (h : ins0 ≠ d0) :
    lcpLen (sys ++ tools ++ (d0 :: drest))
      (sys ++ tools ++ (ins0 :: insrest) ++ (d0 :: drest) ++ extra)
      = (sys ++ tools).length := by
  have hleft :=
    lcpLen_append_left (sys ++ tools) (d0 :: drest)
      ((ins0 :: insrest) ++ (d0 :: drest) ++ extra)
  have hne : lcpLen (d0 :: drest)
      (ins0 :: (insrest ++ (d0 :: drest) ++ extra)) = 0 := by
    simpa [List.append_assoc] using lcpLen_cons_ne d0 ins0 drest
      (insrest ++ (d0 :: drest) ++ extra) (Ne.symm h)
  simp [List.append_assoc] at hleft hne ⊢
  rw [hleft, hne, Nat.add_zero]

/-- Naive top-k header change: LCP is only the system prompt — **0** tool tokens
    and **0** dialogue tokens survive. -/
theorem lcpLen_naiveActiveSet {α : Type} [BEq α] [LawfulBEq α]
    (sys : List α) (t0 t0' : α) (trest trest' dialogue extra : List α)
    (hne : t0 ≠ t0') :
    lcpLen (sys ++ (t0 :: trest) ++ dialogue)
      (sys ++ (t0' :: trest') ++ dialogue ++ extra)
      = sys.length := by
  have hleft :=
    lcpLen_append_left sys (t0 :: trest ++ dialogue)
      (t0' :: trest' ++ dialogue ++ extra)
  have hz : lcpLen (t0 :: (trest ++ dialogue))
      (t0' :: (trest' ++ dialogue ++ extra)) = 0 := by
    simpa [List.append_assoc] using
      lcpLen_cons_ne t0 t0' (trest ++ dialogue) (trest' ++ dialogue ++ extra) hne
  simp [List.append_assoc] at hleft hz ⊢
  rw [hleft, hz, Nat.add_zero]

end AgentToolSearch.PrefixCache
