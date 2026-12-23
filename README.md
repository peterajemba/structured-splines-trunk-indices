# Structured splines indices of trunk deformity

Code for the paper *Structured splines indices of trunk deformity: accuracy,
robustness and repeatability on repeat surface scans* (P. O. Ajemba,
submitted to Computer Methods and Programs in Biomedicine).

The method cuts the trunk of a surface scan into cross-sections along its
centerline, fits each section with a closed B-spline, and reads whole-trunk
and lower-trunk twist, bend and tilt in a frame anchored at the pelvis. Each
angle is reported as two curves (rise and fall) beside its signed range.

## What is here

| Path | What it is |
|---|---|
| `ssm/` | the library: slicing, closed B-splines and dominant points, the indices (`indices_v2.py`; `indices.py` is the earlier thesis form, kept for comparison), frames, pelvis pose, baselines, synthetic torsos, the public body loader, scan loaders and the Poisson surface fit for raw scans |
| `experiments/run_v2.py` | synthetic torsos, invariance and noise, the 17 public bodies, speed (Sections 5.1 to 5.2) |
| `experiments/run_robustness_v2.py` | robustness to scanning defects and simulated repeat scans (Section 5.3) |
| `experiments/run_ieee_repeat.py` | repeatability on the IEEE IC 3DBP repeat scans (Section 5.4) |
| `experiments/compare_vitus_ss20.py`, `check_rebuild_control.py` | the controls for the Vitus surface fit (Section 4.6) |
| `experiments/make_paper3_figures.py` | Figs. 1 to 5 |
| `experiments/fetch_makehuman.py` | downloads the public MakeHuman body data |
| `tests/` | unit tests: `python -m pytest tests` |
| `results/v2/` | results on the synthetic torsos and public bodies |

## Install

    python -m pip install -r requirements.txt

Python 3.11 or later. Open3D is needed only for the Poisson surface fit of
raw Vitus scans.

## Data

Nothing is downloaded automatically, and no scan data is included.

- **MakeHuman bodies (CC0 1.0).** `python experiments/fetch_makehuman.py`
  puts the base mesh, its 16 macro shape targets, the default skeleton with
  its skin weights and the assets licence in
  `data/makehuman/`.
- **IEEE IC 3DBP repeat scans (CC BY-NC-SA 4.0).** Available from IEEE
  DataPort (DOI 10.21227/2akb-0v63) with a free IEEE account. They are not
  redistributed here, and neither are per-scan results. Unzip the download so
  that `data/ieee_ic_3dbp/raw/` holds `Basic Information.csv`,
  `Body Measurements.csv` and the unzipped `3D avatars OBJ` folder, then run
  `python experiments/run_ieee_repeat.py`.

## Reproducing the paper

    python experiments/fetch_makehuman.py
    python experiments/run_v2.py
    python experiments/run_robustness_v2.py
    python experiments/run_ieee_repeat.py        # needs the IEEE IC 3DBP scans
    python experiments/make_paper3_figures.py

## Licence

MIT, see `LICENSE`. The data sets keep their own licences.

## Citation

If you use this code, please cite the paper above.
