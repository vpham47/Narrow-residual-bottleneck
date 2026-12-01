"""Consolidate ext5 task-diversity results into a table. Safe to run any time."""
from __future__ import annotations
import glob, json
from pathlib import Path
WS = Path(__file__).resolve().parent
OUT = WS / "custom_outputs"


def famscale(mk):
    import custom_experiment as ce
    s = ce.MODEL_SPECS.get(mk, {})
    return s.get("model_family", "?"), s.get("parameter_scale", "?")


def main():
    rows = []
    for p in sorted(glob.glob(str(OUT / "ext5_*_summary.json"))):
        d = json.loads(Path(p).read_text())
        task, mk = d.get("task"), d.get("model_key")
        if not task or not mk:
            continue
        fam, sc = famscale(mk)
        for k, v in d.items():
            if k.startswith("shard"):
                rows.append({"task": task, "family": fam, "scale": sc, "shard": k,
                             "n_valid": v["n_valid"], "cut_found": v["cut_found_rate"],
                             "narrow": v["narrow_rate"], "size": v["mean_cut_size"],
                             "pool": v["mean_n_pool"], "null": v["mean_null_enlarged"],
                             "ctrl": v["mean_null_control_only"]})
    lines = ["# This project — Ext-5 Task-Diversity Results (consolidated)", "",
             f"_{len(rows)} cells. Multi-hop QA (HotpotQA) + Math (GSM8K). Auto-generated._", "",
             "| task | family | scale | shard | n | cut_found | narrow | size | pool | null_enlarged | null_ctrl |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["task"], x["family"], x["shard"])):
        lines.append(f"| {r['task']} | {r['family']} | {r['scale']} | {r['shard']} | {r['n_valid']} | "
                     f"{r['cut_found']:.2f} | {r['narrow']:.2f} | {r['size']:.2f} | {r['pool']:.1f} | "
                     f"{r['null']:.3f} | {r['ctrl']:.3f} |")
    tasks = sorted({r["task"] for r in rows}); fams = sorted({r["family"] for r in rows})
    lines += ["", f"_coverage: tasks={tasks}, families={fams}, "
              f"{sum(r['n_valid'] for r in rows)} valid cases total_"]
    done = (OUT / "EXT5_MATRIX_DONE").exists()
    lines += ["", f"**Matrix status: {'COMPLETE' if done else 'IN PROGRESS (partial)'}**"]
    (WS / "analysis" / "ext5_task_diversity_results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote analysis/ext5_task_diversity_results.md ({len(rows)} cells, {'COMPLETE' if done else 'partial'})")
    for r in sorted(rows, key=lambda x: (x["task"], x["family"])):
        print(f"  {r['task']:7s} {r['family']:8s} {r['shard']}: cut={r['cut_found']:.2f} null={r['null']:.3f} ctrl={r['ctrl']:.3f}")


if __name__ == "__main__":
    main()
