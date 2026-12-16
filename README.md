# TSVD for 2D X-ray tomography (MATH 176 mini-project)

**Authors:** Kaye Adolfo, Arn-Paul Bacat, and Mark Besares

Compares naive inversion (`x = A\b`) with Truncated SVD on noisy X-ray data (with 1.00% geometric
modeling mismatch), and tests whether the L-curve picks a good truncation index `k` (against the
oracle `k` and Morozov's discrepancy principle).

Adapted from the RICAM 2022 tomography MATLAB codes by Samuli Siltanen and Jennifer L. Mueller
(https://github.com/ssiltane/RICAM2022tomography), based on *Linear and Nonlinear Inverse Problems
with Practical Applications* (SIAM, 2012), Chapter 4.

## How to reproduce everything
Requires MATLAB with the Image Processing Toolbox (`radon` and `imrotate`).

1. Clone or download this repository (contains `pics/PlayDohPhantom_128.png` and the `XR01`/`XR02` setup scripts).
2. Open MATLAB in the repository folder.
3. Run `run_tsvd`.

On a fresh clone, the first run automatically generates `data/RadonMatrix.mat` and `data/sinograms.mat`,
then computes the SVD of the 3700 x 16384 matrix (a few minutes, about 2 GB of memory) and stores it
in `cache/`. Both `data/` and `cache/` are excluded from git (see `.gitignore`); later runs reuse them.

Outputs (mapped to the report):
- `figures/fig1_singular_values.png` (Fig. 1) - singular values and Discrete Picard plot at 1% noise
- `figures/fig2_naive_vs_tsvd.png` (Fig. 2) - ground truth, naive `A\b`, and TSVD at 1% and 5% noise
- `figures/fig3_lcurves.png` (Fig. 3) - L-curves at each noise level, with the three choices of `k`
- `figures/fig4_error_vs_k.png` (Fig. 4) - true relative error against `k` (linear x-axis) with all three rules
- `figures/fig5_tsvd_versus_k.png` (Fig. 5) - TSVD images across `k` at 1% noise (including discrepancy and L-curve)
- `results_table.csv` (Table I) - `A\b`, untruncated TSVD, and chosen `k` and error for each noise level

## Settings (top of `run_tsvd.m`)
| Setting | Value | Meaning |
|---|---|---|
| `N` | 128 | image is 128 x 128 (`pics/PlayDohPhantom_128.png`) |
| angles | 20 | X-ray directions from -90 to 81 degrees (`P = 185` bins) |
| `use_inv_crime` | `false` | rotated-phantom sinogram (~14.99 deg) for 1.00% modeling mismatch |
| `noise_levels` | 0.1%, 1%, 5% | Gaussian noise, relative to the norm of the clean data |
| `rng(1)` | seed 1 | fixed seed before the noise loop for reproducibility |
| `curv_step` | 10 | step `h` used to estimate L-curve Menger curvature |
| `svd_tol` | 1e-10 | cutoff for numerical rank (`r = 3212`) |