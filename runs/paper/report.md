# Can feature centering change token agreement?

**Result.** With the ambient value eigenvalues held at (3, 2, −1), rotating their directions relative to the feature-mean axis changes the compressed spectrum seen by LayerNorm. At 90°, ideal LayerNorm ended in opposition for **97/1024 pairs (9.47%)** at layer 10,000. Three-dimensional ambient L2 recorded 0 opposition and 0 unresolved labels across 24 angles at this horizon. The paper establishes the open-basin claim analytically.

## Model and paired design

Tokens are rows of a float64 array with axes batch × tokens × features. All tokens update synchronously from the previous layer's token mean. The orthonormal axes are p=(1,−1,0)/√2, q=(1,1,−2)/√6 and e=(1,1,1)/√3. We hold η=0.1 and the eigenvalues of Fω at (3,2,−1), with aω=q cosω+e sinω and bω=−q sinω+e cosω. Then Fω=3ppᵀ+2aωaωᵀ−bωbωᵀ, while QᵀFωQ=diag(3,κ), Q=[p q], κ=3cos²ω−1.

Ambient L2 normalizes x+η mean(x)Fωᵀ by its Euclidean norm. Physical LayerNorm centers the same residual across features and divides by the square root of its population feature variance plus ε. With unit gains, zero biases and x=√3uQᵀ, its exact reduced map is h=u+η mean(u)Aωᵀ followed by h/√(‖h‖²+ε). Ideal ε=0 tokens have unit norm in u coordinates; positive-ε states are allowed to change radius.

One Gaussian array of shape (1024,2,3), seed 20261206, supplies all 24 sweep angles and both methods. Each L2 row is normalized without centering; LayerNorm centers the same raw row first. This pairs raw draws across conditions, though centering changes the initial direction. Figure 1 instead holds the centered initial tokens exactly equal. The separate pilot uses seed 20261204. The exact boundary ω*=54.73561031725° uses A=diag(3,0); the independently constructed physical F agrees on compression to roundoff.

At each horizon, principal error is min over a **single common sign** σ of maxᵢ‖uᵢ−σp‖; opposition error is ‖(u₁+u₂)/2‖. Each label uses a strict error < 1e-05. Other states are unresolved. Physical ideal LayerNorm is divided by √3 for these metrics. No trajectory stops at an early tolerance crossing.

![Figure 1. Same centered tokens, two outcomes.](figures/figure_1.png)

**Figure 1.** Ideal reduced LayerNorm at 0° and 90°, starting from the same chart state α=0.10, s=0.12 radians. Arrows show token identities at layer 0 and the matched layer 200; all circles and p,q axes have equal aspect and scale. The two cosine traces start at -0.971338; +1 means agreement and −1 opposition. These are two deterministic trajectories, not probability estimates. Ambient eigenvalues and η remain fixed. [Vector PDF](figures/figure_1.pdf).

## Transition, frequency and basin geometry

For κ>0 the paper’s sufficient consensus theorem gives almost-everywhere principal consensus: A is symmetric, its largest eigenvalue is simple, its second eigenvalue is positive, and η‖A‖₂<1/2. At κ=0, the separate two-token energy argument still proves almost-everywhere consensus. For κ<0, principal consensus remains locally stable while an open neighborhood approaches the antipodal fixed family. The signed normal factor at (p,−p) is 1+0.1κ; the family also has a neutral tangential factor of one. An individual point in that family is not an asymptotically stable isolated equilibrium.

| Rotation (degrees) | Principal | Opposite | Unresolved | Opposition: estimate [95% Wilson interval] |
|---|---:|---:|---:|---|
| 0 | 1024 | 0 | 0 | 0.00% [0.00, 0.37] |
| 45 | 1024 | 0 | 0 | 0.00% [0.00, 0.37] |
| 54.73561032 (exact boundary) | 1024 | 0 | 0 | 0.00% [0.00, 0.37] |
| 55 | 1023 | 1 | 0 | 0.10% [0.02, 0.55] |
| 60 | 998 | 26 | 0 | 2.54% [1.74, 3.69] |
| 75 | 944 | 80 | 0 | 7.81% [6.32, 9.62] |
| 90 | 927 | 97 | 0 | 9.47% [7.83, 11.42] |

All rows have 1024 paired raw starts and report layer 10,000. The ambient L2 counts and every sampled angle are in [the full interval table](opposition_intervals.csv). These intervals describe individual conditions. Shared draws correlate the estimates across angles and methods. At 55° the opposition count is 1. The exact-boundary random experiment has 0 unresolved starts at the long horizon.

![Figure 2. Spectral transition and empirical opposition.](figures/figure_2.png)

**Figure 2.** Top: analytic and centrally differenced signed one-step transverse factors, h=1e-06, at normalized perturbations of (p,−p). Maximum absolute discrepancy is 8.64e-13. The horizontal line is neutral factor one; the vertical line marks ω*. Bottom: opposition fractions at layer 10,000 for 1024 paired raw starts per angle, with 95% Wilson intervals including zero counts. Unresolved totals appear in-panel; per-angle counts accompany the data. The ambient F spectrum, η and sampling are fixed. [Vector PDF](figures/figure_2.pdf).

Between layers 2,000 and 10,000, 5 method–angle–trial labels changed, including **0 changes away from an earlier principal/opposite label**. These counts are repeated uses of paired trials, not counts of independent people or samples. All transitions, including zero cells, are saved in [label_transitions.csv](label_transitions.csv).

- ideal_layernorm, 55°: unresolved → opposite: 1
- ideal_layernorm, 56°: unresolved → opposite: 3
- ideal_layernorm, 85°: unresolved → principal: 1

![Figure 3. Basin geometry and exact invariant sets.](figures/figure_3.png)

**Figure 3.** A common 101×101 radian grid in α∈[−0.7,0.7], s∈[−0.35,0.35], evaluated to layer 10,000 at tolerance 1e-05. Initialization is u₁=v cos s+w sin s, u₂=−v cos s+w sin s, v=(cosα,sinα), w=(−sinα,cosα). Pixels are nearest-neighbor, with α horizontal and s vertical. The black s=0 line is sampled exact antipodal fixed states; it has no area. At κ=0, α=0 also has zero horizontal mean and is fixed, even off s=0; purple marks that set. Their one-step residuals are checked below 1e-12. Nonprincipal agreement at exceptional symmetric starts and unresolved states have separate colors. There are 4 unresolved boundary-grid states. These grid counts are not random-start probabilities. [Vector PDF](figures/figure_3.pdf).

## Proof identities, local positive epsilon and the L2 control

The independent verification stream (seed 20261205) checked 600 states: n∈{2,5}, diagonal spectra (3,1,−2), (3,0,−2), (3,−1,−2), and 100 states per combination. Gaussian directions were projected to each sphere's tangent plane and scaled to RMS token norm one. Central differences used row-normalized perturbed inputs. Maximum derivative error in the averaged product norm was **1.475e-10**. For E=½ mean(u)ᵀA mean(u), the minimum slack in E(f(u))−E(u)−(1−η‖A‖₂)meanᵢ‖fᵢ(u)−uᵢ‖²/η was **2.941e-06**. Both checks meet the specified thresholds; indefinite and singular cases check identities beyond the global theorem's hypotheses.

For positive ε, A=diag(3,0.5), t₁=1.3, and the common equilibrium radius is R*=√(1−ε/t₁²). Unconstrained central differences retain radial changes. At ε=0.2:

| Mode | Predicted signed factor | Measured signed factor |
|---|---:|---:|
| common transverse | 0.807692308 | 0.807692308 |
| disagreement transverse | 0.769230769 | 0.769230769 |
| common radial | 0.118343195 | 0.118343195 |
| disagreement radial | 0.091033227 | 0.091033227 |

![Figure 4. Positive-epsilon local predictions against measurements.](figures/figure_4.png)

**Figure 4.** Four signed mode factors at each ε∈{0.01,0.2,0.5}, using two equal tokens at R*p, A=diag(3,0.5), η=0.1 and unconstrained central difference step 1e-06. Paired dots separate predicted and measured symbols horizontally for readability; each pair shares one ε. Maximum absolute factor error is 3.264e-11; maximum equilibrium residual is 1.110e-16. The factors are 1.05/1.3, 1/1.3, ε/1.3² and ε/1.3³. This checks a **local** stability prediction without estimating global positive-ε basin frequencies. [Vector PDF](figures/figure_4.pdf).

The separately named **ordinary L2, 2D counterexample** uses diag(3,−1) and η=0.1, with no feature centering. The chart start α=0.1,s=0.12 ended with opposition error 8.356e-17 at layer 10000; its normal multiplier is 0.9. This illustrates our open-basin construction and contradicts the almost-everywhere assertion of **Theorem 1 as printed in Altafini, arXiv:2610.13518v1, Section III**, whose assumptions admit this matrix and step. The printed Lemma 5 uses a principal-axis perturbation excluded by the tangent-space constraint. The ambient L2 comparison here has eigenvalues (3,2,−1), so its second positive direction supplies a separate valid consensus argument. [Source paper, version 1](https://arxiv.org/html/2610.13518v1#S3). See Section 2 of the [project paper](../../output/pdf/layernorm-consensus-paper.pdf) for the proof.

## Reproduction and limits

The pilot recorded the following principal/opposite/unresolved counts. Ideal LayerNorm: 0°: 256/0/0; 45°: 256/0/0; 55°: 256/0/0; 60°: 251/5/0; 75°: 239/17/0; 90°: 234/22/0. Ambient L2: 0°: 256/0/0; 90°: 256/0/0. The default pilot has a dedicated regression test. Tests also cover direct physical/reduced equivalence, a non-diagonal symmetric derivative fixture, batch independence, token permutation and singular normalization failures.

Run the [README reproduction commands](../../README.md) from a clean environment. The one-command experiment/figure/report pipeline is `python -m layernorm_consensus pipeline --profile paper --out runs/reproduction`. Plot and report can regenerate independently from saved results; no weights, GPU or original project folder are needed. [Run manifest](manifest.json) records actual configuration, seeds, versions, source hashes and timings. Numerical runtime was **30.577 seconds**, with peak process RSS 41.6 MiB on macOS-27.2.1-arm64-arm-64bit-Mach-O. Batches retain only checkpoint or terminal states, not full random-trial histories.

Finite horizons and tolerance labels do not prove asymptotic frequencies. The finite sample cannot exclude rare events, and the chosen basin window is not a probability distribution. The 4 unresolved boundary-grid starts remain explicitly unresolved; the analytic equality-case result does not prescribe convergence time. Exact invariant-set labels distinguish known initializations from finite-precision residuals. The scope is tied symmetric weights, uniform attention, unit gains and zero biases; trained transformers and general multihead attention are separate questions.
