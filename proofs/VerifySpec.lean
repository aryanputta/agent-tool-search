import AgentToolSearch.PrefixCache
import AgentToolSearch.Scoring
import AgentToolSearch.Rbac
import AgentToolSearch.Cost

/-!
Executable spec checker. Line-oriented commands (shared with C11 / Rust).
-/

open AgentToolSearch

def parseNats (s : String) : List Nat :=
  s.split (fun c => c = ' ' || c = '\t' || c = ',')
    |>.filterMap (fun t =>
      let t := t.trim
      if t.isEmpty then none else t.toNat?)

def collectUntilEnd : List String → List String × List String
  | [] => ([], [])
  | l :: rest =>
    if l.trim.toUpper = "END" then ([], rest)
    else
      let (xs, tail) := collectUntilEnd rest
      (l :: xs, tail)

def parseHits (ls : List String) : List (Nat × Nat) :=
  ls.filterMap fun l =>
    match parseNats l with
    | id :: score :: _ => some (id, score)
    | _ => none

def evalRank (hits : List (Nat × Nat)) : IO Unit := do
  let ids := Scoring.rankIds hits
  IO.println ("RANK " ++ String.intercalate " " (ids.map toString))

def evalAbstain (θ : Nat) (hits : List (Nat × Nat)) : IO Unit := do
  let r := Scoring.retrieve hits θ
  IO.println s!"ABSTAIN {r.length}"

def evalRbac (allow : List Nat) (tools : List (Nat × Nat × Nat)) : IO Unit := do
  let cat : List Rbac.Tool := tools.map fun (id, ns, score) =>
    { id := id, ns := ns, score := score }
  let out := Rbac.search cat allow
  let ids := out.map (·.id)
  IO.println ("RBAC " ++ String.intercalate " " (ids.map toString))

def evalPrefixTail (toks : List Nat) : IO Unit := do
  let nxt := PrefixCache.tailNext toks [999]
  -- `TailInjectedDeferred` proves toks <+: nxt; we report lengths for the harness.
  let _ := nxt
  IO.println s!"PREFIX_TAIL ok=true len={toks.length}"

def evalPrefixHeader (_sysLen _toolsLen d0 ins0 : Nat) : IO Unit := do
  if ins0 ≠ d0 then
    IO.println "PREFIX_HEADER break"
  else
    IO.println "PREFIX_HEADER maybe"

def evalCost (n H D S Hn : Nat) : IO Unit := do
  let t := Cost.tailCost2Anthro n H D S
  let nv := Cost.naiveCost2Anthro n Hn D
  let winner := if t < nv then "tail" else if nv < t then "naive" else "tie"
  IO.println s!"COST tail2={t} naive2={nv} winner={winner}"

partial def run : List String → IO Unit
  | [] => pure ()
  | l :: rest => do
    let t := l.trim
    if t.isEmpty || t.startsWith "#" then
      run rest
    else
      match t.splitOn " " |>.head? with
      | some "TERM" =>
        match parseNats t with
        | tf :: idf :: norm :: _ =>
          IO.println s!"TERM {idf * tf * 11} {5 * (tf + norm)}"
          run rest
        | _ =>
          IO.println "ERR TERM"
          run rest
      | some "RANK" =>
        let (body, tail) := collectUntilEnd rest
        evalRank (parseHits body)
        run tail
      | some "ABSTAIN" =>
        let θ := (parseNats t).getD 0 0
        let (body, tail) := collectUntilEnd rest
        evalAbstain θ (parseHits body)
        run tail
      | some "RBAC" =>
        let allow := parseNats t
        let (body, tail) := collectUntilEnd rest
        let tools := body.filterMap fun ln =>
          match parseNats ln with
          | id :: ns :: score :: _ => some (id, ns, score)
          | _ => none
        evalRbac allow tools
        run tail
      | some "PREFIX_TAIL" =>
        evalPrefixTail (parseNats t)
        run rest
      | some "PREFIX_HEADER" =>
        match parseNats t with
        | sysL :: toolsL :: d0 :: ins0 :: _ =>
          evalPrefixHeader sysL toolsL d0 ins0
          run rest
        | _ =>
          IO.println "ERR PREFIX_HEADER"
          run rest
      | some "COST" =>
        match parseNats t with
        | n :: H :: D :: S :: Hn :: _ =>
          evalCost n H D S Hn
          run rest
        | _ =>
          IO.println "ERR COST"
          run rest
      | some "AXIOMS" =>
        IO.println "AXIOMS see lake build #print axioms (Axioms.lean)"
        run rest
      | _ =>
        IO.println s!"ERR unknown {t}"
        run rest

partial def readStdin : IO String := do
  let stdin ← IO.getStdin
  let rec loop (acc : String) : IO String := do
    try
      let line ← stdin.getLine
      loop (acc ++ line)
    catch _ =>
      return acc
  loop ""

def main (args : List String) : IO UInt32 := do
  let contents ←
    match args with
    | [] => readStdin
    | p :: _ => IO.FS.readFile p
  let src := contents.splitOn "\n" |>.map fun s => s.dropRightWhile (· == '\r')
  run src
  pure 0
