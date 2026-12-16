import os
import json
import glob
from collections import defaultdict
from pathlib import Path

def generate_alfred_task_breakdown():
    drive_root = Path(r"G:\My Drive\VLA-project")
    results_dir = drive_root / "results" / "alfred"
    
    def parse_split(split, arm):
        dir_p = results_dir / split / arm
        files = sorted(dir_p.glob("episodes.*.jsonl"))
        recs = []
        for f in files:
            for l in open(f, encoding="utf-8", errors="replace"):
                if l.strip():
                    try:
                        recs.append(json.loads(l))
                    except Exception:
                        pass
        by_type = defaultdict(lambda: {"n": 0, "succ": 0, "gc": 0, "tot_gc": 0})
        for r in recs:
            t = r.get("type", "unknown")
            by_type[t]["n"] += 1
            if r.get("success"):
                by_type[t]["succ"] += 1
            by_type[t]["gc"] += r.get("completed_goal_conditions", 0)
            by_type[t]["tot_gc"] += r.get("total_goal_conditions", 0)
        return by_type

    seen_flat = parse_split("valid_seen", "flat_g_s0")
    seen_hier = parse_split("valid_seen", "hierarchical_g_s0")
    unseen_flat = parse_split("valid_unseen", "flat_g_s0")
    unseen_hier = parse_split("valid_unseen", "hierarchical_g_s0")
    
    task_types = [
        ("pick_and_place_simple", "Pick & Place (Simple)"),
        ("pick_clean_then_place_in_recep", "Pick, Clean & Place"),
        ("pick_heat_then_place_in_recep", "Pick, Heat & Place"),
        ("pick_cool_then_place_in_recep", "Pick, Cool & Place"),
        ("pick_two_obj_and_place", "Pick Two Objects & Place"),
        ("pick_and_place_with_movable_recep", "Pick & Place (Movable Recep)"),
        ("look_at_obj_in_light", "Examine Object in Light"),
    ]
    
    table5_latex = []
    table5_latex.append("% ==========================================================================")
    table5_latex.append("% TABLE 5: ALFRED Per-Task Type Performance Breakdown across Valid Splits")
    table5_latex.append("% ==========================================================================")
    table5_latex.append(r"\begin{table*}[t]")
    table5_latex.append(r"\centering")
    table5_latex.append(r"\caption{ALFRED per-task type performance breakdown: Goal-Condition Success Rate (GC-SR) and Success Rate (SR).}")
    table5_latex.append(r"\begin{tabular}{lcccccccc}")
    table5_latex.append(r"\toprule")
    table5_latex.append(r" & \multicolumn{4}{c}{\textbf{Valid Seen}} & \multicolumn{4}{c}{\textbf{Valid Unseen}} \\")
    table5_latex.append(r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}")
    table5_latex.append(r"\textbf{Task Type} & \multicolumn{2}{c}{Flat Baseline} & \multicolumn{2}{c}{Hierarchical (Ours)} & \multicolumn{2}{c}{Flat Baseline} & \multicolumn{2}{c}{Hierarchical (Ours)} \\")
    table5_latex.append(r" & SR (\%) & GC-SR (\%) & SR (\%) & GC-SR (\%) & SR (\%) & GC-SR (\%) & SR (\%) & GC-SR (\%) \\")
    table5_latex.append(r"\midrule")
    
    for key, label in task_types:
        sf = seen_flat[key]
        sh = seen_hier[key]
        uf = unseen_flat[key]
        uh = unseen_hier[key]
        
        sf_sr = sf["succ"] / max(sf["n"], 1) * 100
        sf_gc = sf["gc"] / max(sf["tot_gc"], 1) * 100
        sh_sr = sh["succ"] / max(sh["n"], 1) * 100
        sh_gc = sh["gc"] / max(sh["tot_gc"], 1) * 100
        
        uf_sr = uf["succ"] / max(uf["n"], 1) * 100
        uf_gc = uf["gc"] / max(uf["tot_gc"], 1) * 100
        uh_sr = uh["succ"] / max(uh["n"], 1) * 100
        uh_gc = uh["gc"] / max(uh["tot_gc"], 1) * 100
        
        table5_latex.append(f"{label:32s} & {sf_sr:4.1f}\\% & {sf_gc:4.1f}\\% & {sh_sr:4.1f}\\% & {sh_gc:4.1f}\\% & {uf_sr:4.1f}\\% & {uf_gc:4.1f}\\% & {uh_sr:4.1f}\\% & {uh_gc:4.1f}\\% \\\\")
        
    table5_latex.append(r"\bottomrule")
    table5_latex.append(r"\end{tabular}")
    table5_latex.append(r"\label{tab:alfred_task_breakdown}")
    table5_latex.append(r"\end{table*}")
    
    out_tex = "\n".join(table5_latex)
    existing = Path("docs/paper_tables.tex").read_text(encoding="utf-8")
    if "TABLE 5" not in existing:
        Path("docs/paper_tables.tex").write_text(existing + "\n\n" + out_tex + "\n", encoding="utf-8")
        print("Table 5 appended successfully to docs/paper_tables.tex")
    else:
        print("Table 5 already present in docs/paper_tables.tex")

if __name__ == '__main__':
    generate_alfred_task_breakdown()
