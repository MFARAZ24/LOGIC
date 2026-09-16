# Oracle-free semantic evidence gate (v2.3)

This prospective experiment tests whether a deterministic evidence-sufficiency gate reduces unwarranted reports after topology-aware LLM intent grounding. It does not modify or rescore the frozen v2.2 evidence-ablation study.

The benchmark contains 35 newly generated scenarios: five each for explicit wire scope, equipment-ID scope, declared functional aliases, undeclared semantic paraphrases, coordinated multi-branch scope, ambiguous shared deltas, and unmatched references. The paraphrase family deliberately lacks an exact declared anchor, exposing recall lost by an overly conservative gate. Equipment functions, connector and pin changes, identifiers, request templates, scenario order, and seed differ from v2.2. All candidates within a scenario share the same surface pin reassignment.

The frozen v1.3 prompt receives local graph evidence. One LLM call produces the ungated selection. Three paired modes are then evaluated:

1. `ungated_llm`: the structurally valid model selection is propagated unchanged.
2. `evidence_gate`: the gate can remove selected candidates lacking a request-grounded distinguishing anchor, or abstain when none remain. It cannot add candidates or override model abstention/rejection.
3. `gate_only`: a deterministic baseline reports every candidate with a unique normalized request-to-evidence anchor and otherwise abstains; it makes zero LLM calls.

Anchors come only from the request and candidate evidence: entity and endpoint identifiers, wire/harness/net/requirement identifiers, functional names and declared aliases, subsystem metadata, and changed fields or values. An anchor associated with every candidate is not distinguishing. The gate never reads expected actions, candidate labels, roots, affected nodes, paths, or case types.

Preparation, prediction, and scoring are physically separate. Prediction runs while the oracle file is absent, freezes raw and gated selections with SHA-256 provenance, and generates no metrics. Offline scoring later reports candidate/root/impact/path precision, recall, F1 and exact accuracy; action accuracy; false-positive scenario rate; unwarranted-report rate; distractor rejection; gate intervention rate; removed candidates; token use; and latency.

The gate specification and benchmark are frozen with `posthoc_tuning_allowed: false`. Any subsequent method revision requires a new benchmark version and new request templates.
