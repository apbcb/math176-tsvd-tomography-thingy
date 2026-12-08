# TSVD for 2D X-ray tomography (MATH 176 mini-project)

Compares naive inversion (`x = A\b`) with Truncated SVD on noisy X-ray data, and tests whether the
L-curve picks a good truncation index k (against the best possible k and the discrepancy principle).

Built on the RICAM 2022 tomography codes by Samuli Siltanen and Jennifer Mueller:
https://github.com/ssiltane/RICAM2022tomography

## How to reproduce everything
1. Download this repository (it contains Siltanen's `data/` and `pics/` folders).
2. Open MATLAB in the repository folder.
3. Run `run_tsvd`.

The first run computes the SVD of the 3700 x 16384 matrix (a few minutes, about 2 GB of memory) and
stores it in `cache/` (not committed to git, see `.gitignore`). Later runs reuse it.

Outputs:
- `figures/fig1_singular_values.png` - singular values and Picard plot
- `figures/fig2_naive_vs_tsvd.png` - ground truth, naive inversion, TSVD
- `figures/fig3_lcurves.png` - L-curves at each noise level, with the three choices of k
- `figures/fig4_error_vs_k.png` - true error against k
- `figures/fig5_tsvd_versus_k.png` - images for several k
- `results_table.csv` - chosen k and error for each noise level

## Settings (top of `run_tsvd.m`)
| Setting | Value | Meaning |
|---|---|---|
| `N` | 128 | image is 128 x 128 (from the repo's matrix) |
| angles | 20 | X-ray directions from -90 to 81 degrees |
| `noise_levels` | 0.1%, 1%, 5% | Gaussian noise, relative to the norm of the data |
| `rng(1)` | seed 1 | makes the noise reproducible |
| `curv_step` | 10 | step used to estimate L-curve curvature |
| `svd_tol` | 1e-10 | cutoff for numerical rank |
