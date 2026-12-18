import Lake
open Lake DSL

package agentToolSearchProofs

@[default_target]
lean_lib AgentToolSearch

lean_exe «verify-spec» where
  root := `VerifySpec
  supportInterpreter := true
