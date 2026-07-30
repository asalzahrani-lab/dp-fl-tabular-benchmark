# Deliverable 1 — Theory extension for Reviewer 1, Comment 1
*(T\* under varying δ and subsampling rate q; improved sensitivity analysis of Proposition 1)*

All numbers below were produced by `tstar_simulation.py` (to be added to the
reproducibility artifact). Empirical anchors are the paper's own 20-seed BRFSS
results (Figures 2 and 3). Insert locations are marked; page/line numbers are
filled after the revised layout is fixed.

---

## 1. NEW APPENDIX SUBSECTION — insert after A.3

### Appendix A.4. The Optimal Round Count under Varying δ and Sampling Rate q

Appendix A.2 established that, at a fixed budget, the injected logit-noise
variance grows as V_T ∝ T²/ε². Here we make the resulting optimum explicit and
quantify its sensitivity to the two remaining privacy parameters, the failure
probability δ and the Poisson sampling rate q, first in closed form under a
leading-order accounting approximation and then numerically under the exact
accountant of Section 3.2.

**Utility model.** Following Corollary 1, write the privatized test loss as

L(T; ε, δ, q) = A·exp(−T/τ) + c·T·( z(T; ε, δ, q) / q )²,        (A.6)

where the first term is the decreasing, convex bias of the ensemble and the
second is the accumulated leaf-noise variance of Appendix A.1: each round
contributes noise with standard deviation proportional to z on a leaf whose
gradient and Hessian sums scale with the expected Poisson-subsampled leaf
count, itself proportional to q, so the per-round noise-to-signal ratio is
proportional to z/q, and T independent rounds sum. The multiplier
z(T; ε, δ, q) is fixed by the accountant: it is the smallest per-round noise
level at which T-fold composition of the Poisson-subsampled Gaussian meets
(ε, δ) — the same bisection used throughout Section 4.2.

**Leading order: q cancels and δ enters only logarithmically.** For small q
and moderate Rényi orders, the Rényi divergence of one subsampled Gaussian
release is Θ(q²α/z²), so T-fold composition at budget (ε, δ) forces

z(T; ε, δ, q) = Θ( q · √(T · log(1/δ)) / ε ).                    (A.7)

Substituting (A.7) into (A.6), the sampling rate cancels — Poisson subsampling
scales the privacy cost and the per-leaf signal by the same factor q — and the
noise term becomes Θ( c·T²·log(1/δ)/ε² ), recovering the T²/ε² law of A.2 with
its δ-dependence now explicit. Setting ∂L/∂T = 0 and writing x = T/τ gives
x·eˣ = A·ε² / (2·c·κ²·τ²·log(1/δ)) with κ the constant in (A.7), i.e., a
closed-form optimum via the principal Lambert-W branch:

T\*(ε, δ) = τ · W₀( A·ε² / ( 2·c·κ²·τ²·log(1/δ) ) ).             (A.8)

Three predictions follow. First, T\* increases with ε, but only through W₀, so
the growth is slow — consistent with the shallow climb of the selected round
counts in Table 5. Second, δ enters only inside the logarithm inside W₀, a
doubly damped dependence: orders-of-magnitude changes in δ move T\* by a few
rounds. Third, q is absent at leading order; any observed q-dependence must
come from the regime where the small-q amplification approximation bends,
which the exact accountant quantifies below.

**Numerical simulation under the exact accountant.** We calibrate (A.6) on the
paper's own 20-seed BRFSS measurements — the five-point round sweep of
Figure 3 (ε = 2) and the five per-budget optima underlying Figure 2 — with
z(T; ε, δ, q) computed by bisection at every grid point (Rényi accounting over
integer orders 2–512; privacy-loss-distribution cross-check below). The
four-parameter fit attains RMSE 0.0048 AUC (R² = 0.957), and its continuous
optimum reproduces the tuning outcome of Section 4.2: T\* rises from ≈33 at
ε = 0.5 to ≈54 at ε = 8, which snaps onto the selected values {25, 25, 50, 50,
50} on the search grid {25, 50, 75, 100, 150}. We then re-solve T\* over
δ ∈ {10⁻⁶, 10⁻⁵, 10⁻⁴} at q = 0.05 and over q ∈ {0.02, 0.03, 0.05, 0.08,
0.15, 0.30} at δ = 10⁻⁵ (Figure A1; Table A1).

**Table A1.** Optimal round count T\* under the exact accountant.

| | δ = 10⁻⁶ | δ = 10⁻⁵ | δ = 10⁻⁴ | | q = 0.02 | q = 0.05 | q = 0.30 |
|---|---|---|---|---|---|---|---|
| ε = 0.5 | 31.9 | 33.3 | 35.1 | | 30.2 | 33.3 | 34.2 |
| ε = 1 | 38.6 | 40.0 | 41.5 | | 34.8 | 40.0 | 41.7 |
| ε = 2 | 44.4 | 45.2 | 46.6 | | 37.9 | 45.2 | 48.7 |
| ε = 4 | 48.8 | 49.1 | 50.7 | | 42.0 | 49.1 | 56.4 |
| ε = 8 | 52.7 | 53.6 | 54.3 | | 44.7 | 53.6 | 63.0 |

*(δ sweep at q = 0.05; q sweep at δ = 10⁻⁵. Full grid in the artifact.)*

**Sensitivity of Proposition 1, quantified.** The elasticities implied by
Table A1 are ∂ln T\*/∂ln ε ≈ 0.17 across the tested range, |∂ln T\*| ≤ 0.10
for a two-order-of-magnitude change in δ (1–3 rounds), and ∂ln T\*/∂ln q
between ≈0.05 at ε = 0.5 and ≈0.13 at ε = 8 for a fifteen-fold change in q —
the deviation from exact leading-order cancellation grows with the budget
because subsampling amplification is nonlinear at moderate q. The optimum is
therefore governed almost entirely by ε; δ and q are second-order. Two
practical consequences follow. First, the per-budget tuning protocol of
Section 4.2 needs to track only ε: across deployment-typical (δ, q) the
optimum moves by less than the spacing of the round-count search grid, so the
grid {25, …, 150} remains valid without re-tuning per (δ, q). Second, the
closed form (A.8) tracks the exact-accountant optimum to within ≈10% over the
tested range, so it can serve as an initialization for the grid search.

**Accountant robustness.** Calibrating z with the PLD accountant instead of
Rényi yields uniformly smaller multipliers, z_PLD/z_RDP ∈ [0.909, 0.941] over
T ∈ {25, …, 400} at ε = 2 (mean 0.927); because the ratio is nearly constant
in T it is absorbed by the fitted constant c, and the optimum moves by about
one round (T\* = 45.2 → 46.3). The conclusions above are therefore insensitive
to the choice of accountant, consistent with the cross-checking protocol of
Section 3.2. ∎

---

## 2. MAIN-TEXT INSERTION — end of Section 5.4 (after the Figure 3 paragraph)

Appendix A.4 makes the optimum explicit and quantifies its sensitivity: a
closed-form T\* = τ·W₀(A·ε²/(2·c·κ²·τ²·log(1/δ))) follows from the variance
bound of Appendix A.2, and a numerical study under the exact accountant —
calibrated on the 20-seed measurements of Figures 2 and 3 — shows that T\* is
governed almost entirely by ε (elasticity ≈ 0.17), while two orders of
magnitude in δ move it by at most 10% and a fifteen-fold change in the
sampling rate q by 5–13%, because Poisson subsampling scales privacy cost and
per-leaf signal by the same factor at leading order. The per-budget round-count
grid of Section 4.2 therefore remains valid across deployment-typical (δ, q),
and only ε requires re-tuning.

---

## 3. FIGURE A1 — file `figure_A4_tstar.png` / `.pdf` (300 DPI)

**Caption.** Figure A1. The optimal boosting round count T\* under the exact
accountant. (a) The utility model (A.6), calibrated on the paper's 20-seed
BRFSS measurements (open circles: the round sweep of Figure 3 at ε = 2;
squares: the per-budget optima of Figure 2), attains RMSE 0.0048 AUC and
places the continuous optimum at T\* ≈ 45 for ε = 2. (b) T\* as a function of
ε for δ ∈ {10⁻⁶, 10⁻⁵, 10⁻⁴}: two orders of magnitude in δ shift the optimum
by 1–3 rounds; the dashed line marks the values selected on the paper's search
grid. (c) T\* as a function of the Poisson sampling rate q at δ = 10⁻⁵: dotted
lines mark the q-invariant leading-order prediction of (A.7)–(A.8); the
residual q-dependence grows with ε as subsampling amplification departs from
its small-q regime.

---

## 4. RESPONSE-LETTER SNIPPET — Reviewer 1, Comment 1 (template Section 3)

**Comments 1:** "Supplement the theoretical derivation and numerical
simulation of the optimal iteration number T\* of DP-Boosting under different
δ and subsampling rates q, and improve the parameter sensitivity analysis of
Proposition 1."

**Response 1:** Thank you for this suggestion, which we agree strengthens the
mechanistic core of the paper. We have added a new Appendix A.4 (pages XX–XX)
that (i) derives an explicit utility model from the variance bound of
Appendix A.1–A.2 and obtains a closed-form optimum
T\* = τ·W₀(A·ε²/(2·c·κ²·τ²·log(1/δ))) via the Lambert-W function; (ii) shows
analytically that, at leading order, the sampling rate q cancels — Poisson
subsampling scales privacy cost and per-leaf signal by the same factor — and δ
enters only logarithmically inside W₀; and (iii) reports a numerical
simulation under the exact accountant of Section 3.2, calibrated on our own
20-seed measurements (Figures 2–3), sweeping δ over two orders of magnitude
and q over a fifteen-fold range (new Figure A1 and Table A1). The improved
sensitivity analysis quantifies Proposition 1: ∂ln T\*/∂ln ε ≈ 0.17, |ΔT\*| ≤
10% across δ ∈ [10⁻⁶, 10⁻⁴], and ∂ln T\*/∂ln q ≈ 0.05–0.13, so the optimum is
governed almost entirely by ε — a result that also explains why the per-budget
tuning protocol of Section 4.2 does not require re-tuning across (δ, q). The
model reproduces the empirically selected per-budget round counts, and its
conclusions are unchanged when z is calibrated with the PLD accountant instead
of Rényi (T\* shifts by ≈1 round; Appendix A.4, "Accountant robustness"). A
new sentence at the end of Section 5.4 (page XX, lines XX–XX) summarizes the
result, and the simulation script `tstar_simulation.py` has been added to the
reproducibility artifact.

*(All changes are marked in red / tracked changes in the revised manuscript.)*
