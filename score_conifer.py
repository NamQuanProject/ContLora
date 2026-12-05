"""Scores a CONIFER run: AP / forgetting / BWT per decoder, plus the routing diagnostics of every stage.

    python score_conifer.py <run_name>          # e.g. superni_order1_t5_conifer

Metric per task: ROUGE-L for SuperNI runs, exact match otherwise (as in GainLoRA's score.py).
AP = mean score on all tasks after the last stage; Fgt = mean over old tasks of (best earlier score - final score).
"""
import json
import os
import sys


def cl_metrics(rows):
    T = len(rows)
    if not T or any(len(row) != i + 1 for i, row in enumerate(rows)):
        raise ValueError("expected a nonempty triangular stage/task score matrix")
    ap = sum(rows[-1]) / T
    fgt = [max(r[j] for r in rows[j:-1]) - rows[-1][j] for j in range(T - 1)] if T > 1 else []
    bwt = sum(rows[-1][j] - rows[j][j] for j in range(T)) / T
    return {"AP": ap, "Fgt": sum(fgt) / len(fgt) if fgt else 0.0, "BWT": bwt, "stages": T}


def main(run):
    root = os.path.join("logs_and_outputs", run, "outputs")
    with open(os.path.join(root, "task_order.txt")) as f:
        order = f.read().strip().split(",")
    key = "predict_eval_rougeL_for_{}" if "superni" in run else "predict_exact_match_for_{}"
    stage_dirs = []
    for i, t in enumerate(order):
        d = os.path.join(root, f"{i + 1}-{t}")
        if not os.path.exists(os.path.join(d, "conifer_report.json")):
            break
        stage_dirs.append(d)
    if not stage_dirs:
        sys.exit(f"no finished CONIFER stage under {root}")

    out = {"run": run, "stages_done": len(stage_dirs), "decoders": {}, "routing": []}
    reports = []
    for d in stage_dirs:
        with open(os.path.join(d, "conifer_report.json")) as f:
            reports.append(json.load(f))
    if any(not rep.get("experiment_id") for rep in reports) or len({rep["experiment_id"] for rep in reports}) != 1:
        raise ValueError("stale or incompatible experiment settings across stages; reevaluate the complete run")
    decoders = reports[-1]["generated_decoders"]
    for dec in decoders:
        rows = []
        for i, d in enumerate(stage_dirs):
            p = os.path.join(d, f"all_results_{dec}.json")
            if not os.path.exists(p):
                raise ValueError(f"{p}: missing results; evaluate each requested decoder at every stage")
            with open(p) as f:
                res = json.load(f)
            if not reports[i].get("evaluation_id") or res.get("conifer_evaluation_id") != reports[i]["evaluation_id"]:
                raise ValueError(f"{p}: stale or incompatible evaluation; reevaluate this decoder for every stage")
            rows.append([res[key.format(order[j])] for j in range(i + 1)])
        if rows:
            out["decoders"][dec] = {**cl_metrics(rows), "matrix": rows, "budget": res.get("conifer_budget"),
                                    "num_units": res.get("conifer_num_units")}

    for i, d in enumerate(stage_dirs):
        rep = reports[i]
        out["routing"].append({k: rep.get(k) for k in (
            "T", "tau", "num_units", "coverage", "coverage_per_task", "set_size", "novel_rate", "router_top1_acc",
            "gauss_top1_acc", "certificate_valid", "certificate_valid_bound", "certificate_mean",
            "certificate_bound_mean", "damage", "damage_metric", "moment_ridge", "archived_leaf_adapters",
            "archive_adapter_bytes", "compact_adapter_bytes", "compact_checkpoint_bytes")})

    print(f"== {run}: {len(stage_dirs)}/{len(order)} stages")
    print(f"{'decoder':18s} {'AP':>7s} {'Fgt':>7s} {'BWT':>7s}")
    for dec, m in out["decoders"].items():
        print(f"{dec:18s} {m['AP']:7.2f} {m['Fgt']:7.2f} {m['BWT']:7.2f}")
    last = out["routing"][-1]
    print(f"\nrouting after stage {last['T']}: coverage {last['coverage']:.3f}  set size {last['set_size']:.2f}  "
          f"novel {last['novel_rate']:.3f}  units {last['num_units']}  tau {last['tau']:.3g}")
    print(f"  router top-1 acc {last['router_top1_acc']:.3f} (gaussian {last['gauss_top1_acc']:.3f})  "
          f"certificate valid {last['certificate_valid']:.3f} (bound {last['certificate_valid_bound']:.3f}), "
          f"mean D {last['certificate_mean']:.3f}")
    print("  damage of the served adapter: " + "  ".join(f"{k} {v:.4f}" for k, v in last["damage"].items()))
    print("  per-task coverage by stage (first 8 tasks):")
    for r in out["routing"]:
        cov = [r["coverage_per_task"].get(t) for t in order[:min(8, r["T"])]]
        print(f"    stage {r['T']:2d}: " + " ".join(f"{c:.2f}" for c in cov))

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"{run}_conifer.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwritten results/{run}_conifer.json")


if __name__ == "__main__":
    main(sys.argv[1])
