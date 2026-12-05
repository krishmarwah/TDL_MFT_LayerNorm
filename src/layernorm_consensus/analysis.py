"""Derived statistics from persisted results, kept separate from rendering."""
import json
import numpy as np
from .experiments import load_run,read_csv,write_csv
from .metrics import wilson


def summarize(run_path):
    path,manifest = load_run(run_path)
    intervals = []
    for row in read_csv(path/"sweep_counts.csv"):
        n,k = int(row["trials"]),int(row["opposite"])
        lo,hi = wilson(k,n)
        intervals.append(dict(**row,opposition_fraction=k/n,wilson_low=float(lo),wilson_high=float(hi),
                              unresolved_fraction=int(row["unresolved"])/n))
    write_csv(path/"opposition_intervals.csv",intervals)
    transitions = read_csv(path/"label_transitions.csv")
    changed = [r for r in transitions if r["from_label"]!=r["to_label"] and int(r["count"])>0]
    away = [r for r in changed if r["from_label"] in ("principal","opposite")]
    eps = read_csv(path/"epsilon_factors.csv")
    anti = read_csv(path/"antipodal_factors.csv")
    data = np.load(path/"trajectories.npz")
    summary = dict(changed_total=sum(int(r["count"]) for r in changed),
                   changed_away_from_classified_total=sum(int(r["count"]) for r in away),
                   changed_rows=changed,away_rows=away,
                   max_epsilon_factor_error=max(float(r["absolute_error"]) for r in eps),
                   max_epsilon_fixed_residual=max(float(r["fixed_residual"]) for r in eps),
                   max_antipodal_factor_error=max(float(r["absolute_error"]) for r in anti),
                   initial_cosines=data["cosine"][:,0].tolist(),final_cosines=data["cosine"][:,-1].tolist())
    (path/"derived_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return path,manifest,summary
