"""Experiments write numerical artifacts before plotting. Random streams are explicit."""
import csv
import hashlib
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np

from .dynamics import (BOUNDARY, ETA, P, Q, ambient_l2_step, center, chart,
                       energy, evolve_pairs, normalize, physical,
                       physical_layernorm_step, reduced_step, spectrum,
                       tangent_derivative)
from .metrics import LABELS, classify, terminal_errors

SCHEMA = 1
METHODS = ["ideal_layernorm", "ambient_l2_3d"]


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def angles_for_profile(profile):
    values = [0., 45., BOUNDARY, 55., 60., 90.] if profile == "smoke" else [*range(0,91,5),53.,54.,BOUNDARY,56.,57.]
    return np.array(sorted(set(values)), dtype=np.float64)


def checked_evolve(u, a, horizons, cfg):
    """Batch trajectories, concatenate only saved checkpoints."""
    outputs = {h:[] for h in horizons}
    for start in range(0,len(u),cfg["batch_size"]):
        stop = start+cfg["batch_size"]
        matrix = a[start:stop] if a.ndim == 3 else a
        partial = evolve_pairs(u[start:stop], matrix, horizons, cfg["eta"])
        for h in horizons:
            outputs[h].append(partial[h])
    return {h:np.concatenate(x) for h,x in outputs.items()}


def run_pilot(out, cfg):
    raw = np.random.default_rng(cfg["pilot_seed"]).standard_normal((256,2,3))
    rows, all_errors = [], {}
    for method, angles in ((METHODS[0],[0,45,55,60,75,90]), (METHODS[1],[0,90])):
        for angle in angles:
            f, _ = spectrum(angle)
            x = np.sqrt(3)*normalize(center(raw)) if method == METHODS[0] else normalize(raw)
            for _ in range(2000):
                x = physical_layernorm_step(x,f) if method == METHODS[0] else ambient_l2_step(x,f)
            unit = x/np.sqrt(3) if method == METHODS[0] else x
            labels = classify(unit,cfg["tolerance"],P)
            p,o = terminal_errors(unit,P)
            all_errors[f"{method}_{angle}"] = np.column_stack((p,o))
            rows.append(dict(method=method,angle_deg=angle,layer=2000,trials=256,
                             principal=int(sum(labels==0)),opposite=int(sum(labels==1)),
                             unresolved=int(sum(labels==2))))
    np.savez_compressed(out/"pilot.npz",raw=raw,**all_errors)
    write_csv(out/"pilot.csv",rows)
    return rows


def run_sweep(out, cfg, angles):
    raw = np.random.default_rng(cfg["sweep_seed"]).standard_normal((cfg["trials"],2,3))
    init = [normalize(raw@Q),normalize(raw)]
    horizons = cfg["horizons"]
    labels = np.empty((2,len(angles),len(horizons),len(raw)), dtype=np.int8)
    errors = np.empty(labels.shape+(2,), dtype=np.float64)
    states = [np.empty((len(angles),len(horizons),len(raw),2,d)) for d in (2,3)]
    rows, transitions = [], []
    for j, angle in enumerate(angles):
        f,a = spectrum(angle, exact_boundary=(angle == BOUNDARY))
        for mi, matrix in enumerate((a,f)):
            snapshots = checked_evolve(init[mi],matrix,horizons,cfg)
            for hi,h in enumerate(horizons):
                u = snapshots[h]
                labels[mi,j,hi] = classify(u,cfg["tolerance"],None if mi==0 else P)
                pe,oe = terminal_errors(u,None if mi==0 else P)
                errors[mi,j,hi,:,0],errors[mi,j,hi,:,1] = pe,oe
                states[mi][j,hi] = u
                counts = np.bincount(labels[mi,j,hi],minlength=3)
                assert counts.sum() == len(raw)
                rows.append(dict(method=METHODS[mi],angle_deg=float(angle),kappa=float(a[1,1]),
                                 exact_boundary=angle==BOUNDARY,layer=h,trials=len(raw),
                                 principal=int(counts[0]),opposite=int(counts[1]),unresolved=int(counts[2])))
            before,after = labels[mi,j,0],labels[mi,j,-1]
            for old in range(3):
                for new in range(3):
                    transitions.append(dict(method=METHODS[mi],angle_deg=float(angle),
                                            from_layer=horizons[0],to_layer=horizons[-1],
                                            from_label=LABELS[old],to_label=LABELS[new],
                                            count=int(sum((before==old)&(after==new)))))
        print(f"sweep {angle:.8g} degrees complete",flush=True)
    np.savez_compressed(out/"sweep.npz",raw=raw,trial_id=np.arange(len(raw)),
                        angles_deg=angles,horizons=horizons,labels=labels,errors=errors,
                        layernorm_states=states[0],ambient_states=states[1],methods=METHODS)
    write_csv(out/"sweep_counts.csv",rows)
    write_csv(out/"label_transitions.csv",transitions)


def run_basins(out,cfg):
    size = cfg["grid_size"]
    alpha = np.linspace(-.7,.7,size)
    s = np.linspace(-.35,.35,size)
    alpha[size//2],s[size//2] = 0.,0.
    aa,ss = np.meshgrid(alpha,s,indexing="xy")
    initial = chart(aa,ss)
    angles = np.array([45.,BOUNDARY,90.])
    labels, final_states, rows = [], [], []
    for angle in angles:
        _,a = spectrum(angle,exact_boundary=angle==BOUNDARY)
        fixed_mask = (ss.ravel()==0)
        rank_mask = (aa.ravel()==0)&~fixed_mask if angle==BOUNDARY else np.zeros(len(initial),bool)
        known = fixed_mask|rank_mask
        residual = np.linalg.norm(reduced_step(initial[known],a)-initial[known],axis=-1).max()
        assert residual < cfg["invariant_tolerance"]
        final = checked_evolve(initial,a,[cfg["basin_horizon"]],cfg)[cfg["basin_horizon"]]
        observed = classify(final,cfg["tolerance"],other_agreement=True)
        # Only analytically specified grid sets receive invariant labels, after residual validation.
        observed[fixed_mask] = 4
        observed[rank_mask] = 5
        labels.append(observed.reshape(size,size))
        final_states.append(final.reshape(size,size,2,2))
        for code,name in LABELS.items():
            rows.append(dict(angle_deg=float(angle),label=code,name=name,count=int(sum(observed==code)),
                             layer=cfg["basin_horizon"],grid_size=size,fixed_residual=float(residual)))
        print(f"basin {angle:.8g} degrees complete",flush=True)
    np.savez_compressed(out/"basins.npz",alpha_rad=alpha,s_rad=s,angles_deg=angles,
                        labels=labels,initial=initial.reshape(size,size,2,2),final=final_states)
    write_csv(out/"basin_counts.csv",rows)


def run_local(out,cfg,angles):
    h = cfg["finite_difference_step"]
    base = np.array([[[1.,0.],[-1.,0.]]])
    w = np.array([[[0.,1.],[0.,1.]]])
    rows = []
    for angle in angles:
        _,a = spectrum(angle,exact_boundary=angle==BOUNDARY)
        df = (reduced_step(normalize(base+h*w),a)-reduced_step(normalize(base-h*w),a))/(2*h)
        measured = float(np.sum(df*w)/np.sum(w*w))
        predicted = 1+cfg["eta"]*a[1,1]
        rows.append(dict(angle_deg=float(angle),kappa=float(a[1,1]),predicted=predicted,
                         measured=measured,absolute_error=abs(measured-predicted)))
    write_csv(out/"antipodal_factors.csv",rows)
    rows = []
    a = np.diag([3.,.5])
    modes = [("common transverse",np.array([[[0.,1.],[0.,1.]]])),
             ("disagreement transverse",np.array([[[0.,1.],[0.,-1.]]])),
             ("common radial",np.array([[[1.,0.],[1.,0.]]])),
             ("disagreement radial",np.array([[[1.,0.],[-1.,0.]]]))]
    for eps in (.01,.2,.5):
        t1 = 1+cfg["eta"]*3
        radius = np.sqrt(1-eps/t1**2)
        u = np.array([[[radius,0.],[radius,0.]]])
        fixed_residual = float(np.max(np.abs(reduced_step(u,a,epsilon=eps)-u)))
        predictions = [1.05/t1,1/t1,eps/t1**2,eps/t1**3]
        for (name,w),prediction in zip(modes,predictions):
            # Intentionally unconstrained: do not normalize radial perturbations.
            df = (reduced_step(u+h*w,a,epsilon=eps)-reduced_step(u-h*w,a,epsilon=eps))/(2*h)
            measured = float(np.sum(df*w)/np.sum(w*w))
            rows.append(dict(epsilon=eps,mode=name,radius=radius,predicted=prediction,
                             measured=measured,absolute_error=abs(measured-prediction),
                             fixed_residual=fixed_residual))
    write_csv(out/"epsilon_factors.csv",rows)
    a = np.diag([3.,-1.])
    u0 = chart(.1,.12)
    u = checked_evolve(u0,a,[cfg["basin_horizon"]],cfg)[cfg["basin_horizon"]]
    p,o = terminal_errors(u)
    control = dict(name="ordinary_l2_2d_counterexample",kappa=-1,initial_alpha_rad=.1,
                   initial_s_rad=.12,layer=cfg["basin_horizon"],predicted_factor=.9,
                   principal_error=float(p[0]),opposition_error=float(o[0]),
                   label=LABELS[int(classify(u,cfg["tolerance"])[0])])
    transverse = np.array([[[0.,1.],[0.,1.]]])
    df = (reduced_step(normalize(base+h*transverse),a)-reduced_step(normalize(base-h*transverse),a))/(2*h)
    control["measured_factor"] = float(np.sum(df*transverse)/np.sum(transverse*transverse))
    write_csv(out/"l2_2d_control.csv",[control])


def run_audit(out,cfg):
    rng = np.random.default_rng(cfg["audit_seed"])
    h = cfg["finite_difference_step"]
    rows = []
    for n in (2,5):
        for second in (1.,0.,-1.):
            a = np.diag([3.,second,-2.])
            for trial in range(cfg["audit_starts"]):
                u = normalize(rng.standard_normal((1,n,3)))
                w = rng.standard_normal(u.shape)
                w -= u*np.sum(u*w,axis=-1,keepdims=True)
                w /= np.sqrt(np.mean(np.sum(w*w,axis=-1)))
                exact = tangent_derivative(u,w,a)
                fd = (reduced_step(normalize(u+h*w),a)-reduced_step(normalize(u-h*w),a))/(2*h)
                error = float(np.sqrt(np.mean(np.sum((exact-fd)**2,axis=-1))))
                v = reduced_step(u,a)
                s2 = np.mean(np.sum((v-u)**2,axis=-1),axis=1)
                slack = float((energy(v,a)-energy(u,a)-(1-cfg["eta"]*np.linalg.norm(a,2))/cfg["eta"]*s2)[0])
                rows.append(dict(tokens=n,second_eigenvalue=second,trial_id=trial,
                                 derivative_rms_error=error,energy_slack=slack))
    write_csv(out/"audit_checks.csv",rows)
    summary = dict(samples=len(rows),max_derivative_rms_error=max(r["derivative_rms_error"] for r in rows),
                   min_energy_slack=min(r["energy_slack"] for r in rows))
    (out/"audit_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    if summary["max_derivative_rms_error"] >= 1e-7 or summary["min_energy_slack"] < -1e-12:
        raise AssertionError(f"Scientific audit failed: {summary}")


def run_trajectories(out,cfg):
    traces = []
    for angle in (0.,90.):
        _,a = spectrum(angle)
        u = chart(.1,.12)
        history = [u[0].copy()]
        for _ in range(cfg["trajectory_depth"]):
            u = reduced_step(u,a)
            history.append(u[0].copy())
        traces.append(history)
    traces = np.array(traces)
    cosine = np.sum(traces[:,:,0]*traces[:,:,1],axis=-1)
    np.savez_compressed(out/"trajectories.npz",angles_deg=[0.,90.],layers=np.arange(traces.shape[1]),
                        states=traces,cosine=cosine,alpha_rad=.1,s_rad=.12)


def validate_config(cfg):
    for key in ("trials","grid_size","basin_horizon","batch_size","audit_starts","trajectory_depth"):
        if not isinstance(cfg[key],int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["grid_size"] % 2 != 1 or cfg["grid_size"] < 3:
        raise ValueError("grid_size must be odd and >=3 to include invariant axes")
    horizons = cfg["horizons"]
    if (not isinstance(horizons, list) or len(horizons) != 2
            or any(type(layer) is not int for layer in horizons)
            or not 0 < horizons[0] < horizons[1]):
        raise ValueError("horizons must be two increasing positive integers")
    for key in ("tolerance","invariant_tolerance","finite_difference_step"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if cfg["eta"] != ETA:
        raise ValueError("This calibrated study holds eta=0.1 fixed")


def run(out, profile="paper", config=None):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty run: {out}; choose a new --out")
    out.mkdir(parents=True,exist_ok=True)
    # Installed package carries defaults; config files are convenient editable copies.
    cfg = dict(trials=1024,horizons=[2000,10000],grid_size=101,basin_horizon=10000,
               batch_size=4096,tolerance=1e-5,invariant_tolerance=1e-12,eta=.1,
               sweep_seed=20261206,pilot_seed=20261204,audit_seed=20261205,
               audit_starts=100,trajectory_depth=200,finite_difference_step=1e-6)
    if profile == "smoke":
        cfg.update(trials=32,horizons=[20,100],grid_size=11,basin_horizon=100,batch_size=64,audit_starts=3)
    if config:
        cfg.update(json.loads(Path(config).read_text()))
    validate_config(cfg)
    angles = angles_for_profile(profile)
    try:
        revision = subprocess.check_output(["git","rev-parse","HEAD"],stderr=subprocess.DEVNULL,cwd=Path(__file__).parent).decode().strip()
        dirty = bool(subprocess.check_output(["git","status","--porcelain"],cwd=Path(__file__).parent))
    except (OSError,subprocess.CalledProcessError):
        revision,dirty = None,None
    sources = {str(p.relative_to(Path(__file__).parent)):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path(__file__).parent.glob("*.py")}
    versions = {}
    for name in ("numpy","matplotlib","pytest"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    manifest = dict(schema_version=SCHEMA,status="running",profile=profile,config=cfg,
                    started_utc=datetime.now(timezone.utc).isoformat(),angles_deg=angles.tolist(),
                    exact_boundary_deg=BOUNDARY,exact_boundary_reduced_matrix=[[3.,0.],[0.,0.]],
                    methods=METHODS,labels=LABELS,precision="float64",angle_conventions="CLI/figures degrees; basin alpha,s radians",
                    row_convention="batch x tokens x features; synchronous old-state token means; last-axis feature centering",
                    rng="numpy.default_rng PCG64; one raw draw array per experiment, reused across methods/angles",
                    versions=versions,
                    python=sys.version,platform=platform.platform(),git_revision=revision,git_dirty=dirty,
                    source_sha256=sources,memory_strategy="batched two-token updates; two sweep checkpoints, basin terminal states; no early stopping",
                    timings_seconds={})
    path = out/"manifest.json"
    path.write_text(json.dumps(manifest,indent=2)+"\n")
    start = time.perf_counter()
    rng = np.random.default_rng(1)
    bench = normalize(rng.standard_normal((128,2,2)))
    t = time.perf_counter()
    evolve_pairs(bench,np.diag([3.,-1.]),[200])
    manifest["benchmark"] = dict(trials=128,layers=200,seconds=time.perf_counter()-t)
    stages = [("pilot",lambda:run_pilot(out,cfg)),("audit",lambda:run_audit(out,cfg)),
              ("local",lambda:run_local(out,cfg,angles)),("trajectories",lambda:run_trajectories(out,cfg)),
              ("sweep",lambda:run_sweep(out,cfg,angles)),("basins",lambda:run_basins(out,cfg))]
    try:
        for name,fn in stages:
            t = time.perf_counter()
            fn()
            manifest["timings_seconds"][name] = time.perf_counter()-t
            print(f"{name}: {manifest['timings_seconds'][name]:.3f} s",flush=True)
            path.write_text(json.dumps(manifest,indent=2)+"\n")
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        raise
    finally:
        manifest["timings_seconds"]["total_numerical"] = time.perf_counter()-start
        # Darwin reports bytes; Linux reports KiB. Peak is whole process including Python.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest["peak_rss_mib"] = rss/(1024**2 if sys.platform=="darwin" else 1024)
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["artifacts"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in out.iterdir() if p.is_file() and p.name!="manifest.json"}
        path.write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


def load_run(path):
    path = Path(path)
    manifest = json.loads((path/"manifest.json").read_text())
    if manifest.get("schema_version") != SCHEMA or manifest.get("status") != "complete":
        raise ValueError("Run is incomplete or has an incompatible schema")
    required = ["pilot.csv","sweep.npz","sweep_counts.csv","label_transitions.csv","basins.npz",
                "basin_counts.csv","epsilon_factors.csv","antipodal_factors.csv","l2_2d_control.csv",
                "trajectories.npz","audit_summary.json"]
    for name in required:
        if not (path/name).exists():
            raise FileNotFoundError(f"Missing numerical artifact: {path/name}")
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != manifest["artifacts"].get(name):
            raise ValueError(f"Artifact checksum mismatch: {name}")
    return path,manifest


def read_csv(path):
    with open(path,newline="") as f:
        return list(csv.DictReader(f))
