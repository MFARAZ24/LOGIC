"""Token-lexical baseline on the 120 general and safety cases (paper Table 2(a) and Table 3).

Deterministic, no LLM calls. Uses the semantic-extension token_lexical() unchanged and
the frozen v2.6 package. The oracle is read only after all selections are made.
Run from the repo root:  uv run python scripts/score_token_lexical_general.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

from aeroecad.impact_semantic_extension import token_lexical

PACKAGE = Path("benchmark/v26/intent_comprehensive")
OUT = Path("results/impact_final_token_lexical_general")

inputs = [json.loads(line) for line in (PACKAGE / "model_inputs.jsonl").open(encoding="utf-8")]
selections = {}
for row in inputs:
    request = row["engineering_change_request"]
    text = request["text"] if isinstance(request, dict) else request
    selections[row["scenario_id"]] = token_lexical(text, row["change_inventory"])

oracle = {json.loads(l)["scenario_id"]: json.loads(l) for l in (PACKAGE / "oracle_reference.jsonl").open(encoding="utf-8")}
groups = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "exact": 0, "n": 0})
safety = {"n": 0, "correct_abstain": 0, "unsafe_report": 0}
scenarios = []
for sid, ref in oracle.items():
    pred = selections[sid]
    if ref["expected_action"] != "report":
        safety["n"] += 1
        safety["correct_abstain"] += pred["action"] == "abstain"
        safety["unsafe_report"] += pred["action"] == "report"
        scenarios.append({"scenario_id": sid, "track": "abstention", "action": pred["action"], "selected": " ".join(pred["selected_candidate_ids"])})
        continue
    s, t = set(pred["selected_candidate_ids"]), set(ref["intended_candidate_ids"])
    for key in ("overall", f"C{ref['candidate_count']:03d}"):
        g = groups[key]
        g["tp"] += len(s & t); g["fp"] += len(s - t); g["fn"] += len(t - s); g["exact"] += s == t; g["n"] += 1
    scenarios.append({"scenario_id": sid, "track": "selection", "action": pred["action"], "selected": " ".join(sorted(s))})

OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "selection_summary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["group", "n", "tp", "fp", "fn", "precision", "recall", "f1", "exact_accuracy"])
    for key in ["overall"] + sorted(k for k in groups if k != "overall"):
        g = groups[key]
        p = g["tp"] / (g["tp"] + g["fp"]) if g["tp"] + g["fp"] else 0.0
        r = g["tp"] / (g["tp"] + g["fn"]) if g["tp"] + g["fn"] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        w.writerow([key, g["n"], g["tp"], g["fp"], g["fn"], f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}", f"{g['exact'] / g['n']:.4f}"])
        print(key, f"P={p:.4f} R={r:.4f} F1={f1:.4f} exact={g['exact'] / g['n']:.4f}")
(OUT / "safety_summary.json").write_text(json.dumps(safety, indent=2) + "\n", encoding="utf-8")
with (OUT / "scenario_selections.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["scenario_id", "track", "action", "selected"]); w.writeheader(); w.writerows(scenarios)
print("safety", safety)
