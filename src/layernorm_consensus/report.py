"""A short self-contained Markdown report, generated solely from saved tables."""
import hashlib
import json
import time
from .analysis import summarize
from .experiments import read_csv


def report(run_path):
    start = time.perf_counter()
    path,m,s = summarize(run_path)
    cfg = m["config"]
    for i in range(1,5):
        for ext in ("pdf","png"):
            if not (path/"figures"/f"figure_{i}.{ext}").exists():
                raise FileNotFoundError("Report requires all four figures; run plot first")
    intervals = read_csv(path/"opposition_intervals.csv")
    long = cfg["horizons"][-1]
    def condition(angle,method="ideal_layernorm"):
        return next(r for r in intervals if float(r["angle_deg"])==angle and r["method"]==method and int(r["layer"])==long)
    r90 = condition(90)
    r55 = condition(55)
    boundary = condition(m["exact_boundary_deg"])
    ambient_rows = [r for r in intervals if r["method"] == "ambient_l2_3d"
                    and int(r["layer"]) == long]
    ambient_opposition = sum(int(r["opposite"]) for r in ambient_rows)
    ambient_unresolved = sum(int(r["unresolved"]) for r in ambient_rows)
    rows = []
    for angle in (0.,45.,m["exact_boundary_deg"],55.,60.,75.,90.):
        if any(float(r["angle_deg"])==angle for r in intervals):
            r = condition(angle)
            name = "54.73561032 (exact boundary)" if angle==m["exact_boundary_deg"] else f"{angle:g}"
            rows.append(f"| {name} | {r['principal']} | {r['opposite']} | {r['unresolved']} | "
                        f"{100*float(r['opposition_fraction']):.2f}% [{100*float(r['wilson_low']):.2f}, {100*float(r['wilson_high']):.2f}] |")
    table = "\n".join(rows)
    audit = json.loads((path/"audit_summary.json").read_text())
    pilot = read_csv(path/"pilot.csv")
    pilot_counts = "; ".join(f"{r['angle_deg']}°: {r['principal']}/{r['opposite']}/{r['unresolved']}"
                             for r in pilot if r["method"]=="ideal_layernorm")
    ambient_pilot = "; ".join(f"{r['angle_deg']}°: {r['principal']}/{r['opposite']}/{r['unresolved']}"
                             for r in pilot if r["method"]=="ambient_l2_3d")
    transitions = "\n".join(f"- {r['method']}, {float(r['angle_deg']):g}°: {r['from_label']} → {r['to_label']}: {r['count']}"
                               for r in s["changed_rows"])
    if not transitions:
        transitions = "No label changes were observed."
    basin = read_csv(path/"basin_counts.csv")
    boundary_basin_unresolved = next(r["count"] for r in basin if float(r["angle_deg"])==m["exact_boundary_deg"] and r["label"]=="2")
    eps = read_csv(path/"epsilon_factors.csv")
    eps_table = "\n".join(f"| {r['mode']} | {float(r['predicted']):.9f} | {float(r['measured']):.9f} |"
                           for r in eps if float(r["epsilon"])==.2)
    control = read_csv(path/"l2_2d_control.csv")[0]
    warnings = "**Smoke profile: this is a pipeline check, not the full scientific sample.**\n\n" if m["profile"]=="smoke" else ""
    numerical = m["timings_seconds"]["total_numerical"]
    text = f"""# Can feature centering change token agreement?

{warnings}**Result.** With the ambient value eigenvalues held at (3, 2, −1), rotating their directions relative to the feature-mean axis changes the compressed spectrum seen by LayerNorm. At 90°, ideal LayerNorm ended in opposition for **{r90['opposite']}/{cfg['trials']} pairs ({100*float(r90['opposition_fraction']):.2f}%)** at layer {long:,}. Three-dimensional ambient L2 recorded {ambient_opposition} opposition and {ambient_unresolved} unresolved labels across {len(ambient_rows)} angles at this horizon. The paper establishes the open-basin claim analytically.

## Model and paired design

Tokens are rows of a float64 array with axes batch × tokens × features. All tokens update synchronously from the previous layer's token mean. The orthonormal axes are p=(1,−1,0)/√2, q=(1,1,−2)/√6 and e=(1,1,1)/√3. We hold η=0.1 and the eigenvalues of Fω at (3,2,−1), with aω=q cosω+e sinω and bω=−q sinω+e cosω. Then Fω=3ppᵀ+2aωaωᵀ−bωbωᵀ, while QᵀFωQ=diag(3,κ), Q=[p q], κ=3cos²ω−1.

Ambient L2 normalizes x+η mean(x)Fωᵀ by its Euclidean norm. Physical LayerNorm centers the same residual across features and divides by the square root of its population feature variance plus ε. With unit gains, zero biases and x=√3uQᵀ, its exact reduced map is h=u+η mean(u)Aωᵀ followed by h/√(‖h‖²+ε). Ideal ε=0 tokens have unit norm in u coordinates; positive-ε states are allowed to change radius.

One Gaussian array of shape ({cfg['trials']},2,3), seed {cfg['sweep_seed']}, supplies all {len(m['angles_deg'])} sweep angles and both methods. Each L2 row is normalized without centering; LayerNorm centers the same raw row first. This pairs raw draws across conditions, though centering changes the initial direction. Figure 1 instead holds the centered initial tokens exactly equal. The separate pilot uses seed {cfg['pilot_seed']}. The exact boundary ω*={m['exact_boundary_deg']:.11f}° uses A=diag(3,0); the independently constructed physical F agrees on compression to roundoff.

At each horizon, principal error is min over a **single common sign** σ of maxᵢ‖uᵢ−σp‖; opposition error is ‖(u₁+u₂)/2‖. Each label uses a strict error < {cfg['tolerance']:g}. Other states are unresolved. Physical ideal LayerNorm is divided by √3 for these metrics. No trajectory stops at an early tolerance crossing.

![Figure 1. Same centered tokens, two outcomes.](figures/figure_1.png)

**Figure 1.** Ideal reduced LayerNorm at 0° and 90°, starting from the same chart state α=0.10, s=0.12 radians. Arrows show token identities at layer 0 and the matched layer {cfg['trajectory_depth']}; all circles and p,q axes have equal aspect and scale. The two cosine traces start at {s['initial_cosines'][0]:.6f}; +1 means agreement and −1 opposition. These are two deterministic trajectories, not probability estimates. Ambient eigenvalues and η remain fixed. [Vector PDF](figures/figure_1.pdf).

## Transition, frequency and basin geometry

For κ>0 the paper’s sufficient consensus theorem gives almost-everywhere principal consensus: A is symmetric, its largest eigenvalue is simple, its second eigenvalue is positive, and η‖A‖₂<1/2. At κ=0, the separate two-token energy argument still proves almost-everywhere consensus. For κ<0, principal consensus remains locally stable while an open neighborhood approaches the antipodal fixed family. The signed normal factor at (p,−p) is 1+0.1κ; the family also has a neutral tangential factor of one. An individual point in that family is not an asymptotically stable isolated equilibrium.

| Rotation (degrees) | Principal | Opposite | Unresolved | Opposition: estimate [95% Wilson interval] |
|---|---:|---:|---:|---|
{table}

All rows have {cfg['trials']} paired raw starts and report layer {long:,}. The ambient L2 counts and every sampled angle are in [the full interval table](opposition_intervals.csv). These intervals describe individual conditions. Shared draws correlate the estimates across angles and methods. At 55° the opposition count is {r55['opposite']}. The exact-boundary random experiment has {boundary['unresolved']} unresolved starts at the long horizon.

![Figure 2. Spectral transition and empirical opposition.](figures/figure_2.png)

**Figure 2.** Top: analytic and centrally differenced signed one-step transverse factors, h={cfg['finite_difference_step']:g}, at normalized perturbations of (p,−p). Maximum absolute discrepancy is {s['max_antipodal_factor_error']:.2e}. The horizontal line is neutral factor one; the vertical line marks ω*. Bottom: opposition fractions at layer {long:,} for {cfg['trials']} paired raw starts per angle, with 95% Wilson intervals including zero counts. Unresolved totals appear in-panel; per-angle counts accompany the data. The ambient F spectrum, η and sampling are fixed. [Vector PDF](figures/figure_2.pdf).

Between layers {cfg['horizons'][0]:,} and {cfg['horizons'][-1]:,}, {s['changed_total']} method–angle–trial labels changed, including **{s['changed_away_from_classified_total']} changes away from an earlier principal/opposite label**. These counts are repeated uses of paired trials, not counts of independent people or samples. All transitions, including zero cells, are saved in [label_transitions.csv](label_transitions.csv).

{transitions}

![Figure 3. Basin geometry and exact invariant sets.](figures/figure_3.png)

**Figure 3.** A common {cfg['grid_size']}×{cfg['grid_size']} radian grid in α∈[−0.7,0.7], s∈[−0.35,0.35], evaluated to layer {cfg['basin_horizon']:,} at tolerance {cfg['tolerance']:g}. Initialization is u₁=v cos s+w sin s, u₂=−v cos s+w sin s, v=(cosα,sinα), w=(−sinα,cosα). Pixels are nearest-neighbor, with α horizontal and s vertical. The black s=0 line is sampled exact antipodal fixed states; it has no area. At κ=0, α=0 also has zero horizontal mean and is fixed, even off s=0; purple marks that set. Their one-step residuals are checked below {cfg['invariant_tolerance']:g}. Nonprincipal agreement at exceptional symmetric starts and unresolved states have separate colors. There are {boundary_basin_unresolved} unresolved boundary-grid states. These grid counts are not random-start probabilities. [Vector PDF](figures/figure_3.pdf).

## Proof identities, local positive epsilon and the L2 control

The independent verification stream (seed {cfg['audit_seed']}) checked {audit['samples']} states: n∈{{2,5}}, diagonal spectra (3,1,−2), (3,0,−2), (3,−1,−2), and {cfg['audit_starts']} states per combination. Gaussian directions were projected to each sphere's tangent plane and scaled to RMS token norm one. Central differences used row-normalized perturbed inputs. Maximum derivative error in the averaged product norm was **{audit['max_derivative_rms_error']:.3e}**. For E=½ mean(u)ᵀA mean(u), the minimum slack in E(f(u))−E(u)−(1−η‖A‖₂)meanᵢ‖fᵢ(u)−uᵢ‖²/η was **{audit['min_energy_slack']:.3e}**. Both checks meet the specified thresholds; indefinite and singular cases check identities beyond the global theorem's hypotheses.

For positive ε, A=diag(3,0.5), t₁=1.3, and the common equilibrium radius is R*=√(1−ε/t₁²). Unconstrained central differences retain radial changes. At ε=0.2:

| Mode | Predicted signed factor | Measured signed factor |
|---|---:|---:|
{eps_table}

![Figure 4. Positive-epsilon local predictions against measurements.](figures/figure_4.png)

**Figure 4.** Four signed mode factors at each ε∈{{0.01,0.2,0.5}}, using two equal tokens at R*p, A=diag(3,0.5), η=0.1 and unconstrained central difference step {cfg['finite_difference_step']:g}. Paired dots separate predicted and measured symbols horizontally for readability; each pair shares one ε. Maximum absolute factor error is {s['max_epsilon_factor_error']:.3e}; maximum equilibrium residual is {s['max_epsilon_fixed_residual']:.3e}. The factors are 1.05/1.3, 1/1.3, ε/1.3² and ε/1.3³. This checks a **local** stability prediction without estimating global positive-ε basin frequencies. [Vector PDF](figures/figure_4.pdf).

The separately named **ordinary L2, 2D counterexample** uses diag(3,−1) and η=0.1, with no feature centering. The chart start α=0.1,s=0.12 ended with opposition error {float(control['opposition_error']):.3e} at layer {control['layer']}; its normal multiplier is 0.9. This illustrates our open-basin construction and contradicts the almost-everywhere assertion of **Theorem 1 as printed in Altafini, arXiv:2610.13518v1, Section III**, whose assumptions admit this matrix and step. The printed Lemma 5 uses a principal-axis perturbation excluded by the tangent-space constraint. The ambient L2 comparison here has eigenvalues (3,2,−1), so its second positive direction supplies a separate valid consensus argument. [Source paper, version 1](https://arxiv.org/html/2610.13518v1#S3). See Section 2 of the [project paper](../../output/pdf/layernorm-consensus-paper.pdf) for the proof.

## Reproduction and limits

The pilot recorded the following principal/opposite/unresolved counts. Ideal LayerNorm: {pilot_counts}. Ambient L2: {ambient_pilot}. The default pilot has a dedicated regression test. Tests also cover direct physical/reduced equivalence, a non-diagonal symmetric derivative fixture, batch independence, token permutation and singular normalization failures.

Run the [README reproduction commands](../../README.md) from a clean environment. The one-command experiment/figure/report pipeline is `python -m layernorm_consensus pipeline --profile paper --out runs/reproduction`. Plot and report can regenerate independently from saved results; no weights, GPU or original project folder are needed. [Run manifest](manifest.json) records actual configuration, seeds, versions, source hashes and timings. Numerical runtime was **{numerical:.3f} seconds**, with peak process RSS {m['peak_rss_mib']:.1f} MiB on {m['platform']}. Batches retain only checkpoint or terminal states, not full random-trial histories.

Finite horizons and tolerance labels do not prove asymptotic frequencies. The finite sample cannot exclude rare events, and the chosen basin window is not a probability distribution. The {boundary_basin_unresolved} unresolved boundary-grid starts remain explicitly unresolved; the analytic equality-case result does not prescribe convergence time. Exact invariant-set labels distinguish known initializations from finite-precision residuals. The scope is tied symmetric weights, uniform attention, unit gains and zero biases; trained transformers and general multihead attention are separate questions.
"""
    (path/"report.md").write_text(text)
    provenance = dict(runtime_seconds=time.perf_counter()-start,
                      numerical_manifest_sha256=hashlib.sha256((path/"manifest.json").read_bytes()).hexdigest(),
                      report_sha256=hashlib.sha256((path/"report.md").read_bytes()).hexdigest())
    (path/"report_manifest.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(f"Report generated from saved tables: {path/'report.md'}",flush=True)
