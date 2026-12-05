import csv
import json
import numpy as np
import pytest
from layernorm_consensus.experiments import run_pilot,run_audit,run,load_run


def test_pilot_regression(tmp_path):
    rows = run_pilot(tmp_path,dict(pilot_seed=20261204,tolerance=1e-5))
    expected = [(256,0,0),(256,0,0),(256,0,0),(251,5,0),(239,17,0),(234,22,0),(256,0,0),(256,0,0)]
    assert [(r["principal"],r["opposite"],r["unresolved"]) for r in rows] == expected


def test_audit_600(tmp_path):
    run_audit(tmp_path,dict(audit_seed=20261205,audit_starts=100,finite_difference_step=1e-6,eta=.1))
    summary = json.loads((tmp_path/"audit_summary.json").read_text())
    assert summary["samples"]==600
    assert summary["max_derivative_rms_error"]<1e-7
    assert summary["min_energy_slack"]>=-1e-12


def test_smoke_persistence_and_regeneration(tmp_path,monkeypatch):
    out = tmp_path/"smoke"
    manifest = run(out,"smoke")
    assert manifest["status"]=="complete"
    load_run(out)
    data = np.load(out/"sweep.npz")
    assert np.isfinite(data["errors"]).all()
    assert data["labels"].shape[-1]==32
    with open(out/"sweep_counts.csv") as f:
        for r in csv.DictReader(f):
            assert sum(int(r[k]) for k in ["principal","opposite","unresolved"])==32
    # Plot/report are required to use saved results; rerunning dynamics would fail.
    import layernorm_consensus.dynamics as dynamics
    def forbidden(*args,**kwargs):
        raise AssertionError("Rendering must not rerun numerical trajectories")
    monkeypatch.setattr(dynamics,"evolve_pairs",forbidden)
    monkeypatch.setenv("MPLCONFIGDIR",str(tmp_path/"mplconfig"))
    from layernorm_consensus.plots import plot
    from layernorm_consensus.report import report
    plot(out)
    report(out)
    for i in range(1,5):
        for extension in ("png","pdf"):
            assert (out/"figures"/f"figure_{i}.{extension}").stat().st_size>1000
    assert (out/"report.md").exists()
    with pytest.raises(FileExistsError):
        run(out,"paper")
    (out/"sweep_counts.csv").write_text("changed")
    with pytest.raises(ValueError,match="checksum"):
        load_run(out)
