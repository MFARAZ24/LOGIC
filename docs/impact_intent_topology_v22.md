# Topology-aware intent disambiguation (v2.2)

This controlled stress test measures whether deterministic topology evidence reduces false-positive intent grounding when several observed electrical edits have the same surface form. It does not replace the frozen v1.5 held-out evaluation or the v1.9-v2.1 scalability studies.

Each scenario contains four independently qualified J1 connector branches whose source pins all change from `PIN-03` to `PIN-05`. The branches terminate at different equipment, requirements, and verification activities. Requests identify scope using a wire ID, equipment ID, functional equipment description, multiple functional branches, ambiguous approval language, or an absent equipment reference.

The frozen v1.3 system prompt, response schema, model parameters, scenario order, and intended answers remain identical across three evidence conditions:

1. `compact_delta`: current candidate type, entity IDs, operation path, and before/after values.
2. `endpoint_delta`: compact evidence plus changed and peer endpoints, wire, harness, net, and requirement identifiers.
3. `local_graph_delta`: endpoint evidence plus a one-hop typed traceability neighborhood containing functional equipment and subsystem metadata.

Preparation writes a separate hash-bound input file for each condition, a shared oracle-free design file, and a separate oracle reference. Prediction opens only the selected representation and oracle-free designs. The oracle is loaded only by the later scoring command. No oracle correction is performed.

Primary metrics are candidate precision, recall, F1, exact-set accuracy, distractor rejection, false-positive scenario rate, and unwarranted-report rate. Root, affected-node, and typed-path precision, recall, F1, and exact accuracy measure downstream consequences of selection errors. Prompt tokens, output tokens, LLM time, graph time, rejection rate, and action accuracy are also recorded.

The experiment is frozen with `posthoc_tuning_allowed: false`. A malformed response is retained as a rejected output and must not be selectively retried. Existing held-out and scalability predictions remain unchanged.
