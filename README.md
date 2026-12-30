# Learned floor-plan fire-hazard maps for real buildings: reproducibility package

Reproducibility package for the manuscript "Learned floor-plan fire-hazard maps for real buildings: a CFD-grounded
benchmark from a simulator corpus to unseen fire rooms within BIM/IFC buildings" (D. Kim, S. Lee, I.-H. Lee;
Developments in the Built Environment, manuscript DIBE-D-26-02165, under revision).

Contents: FDS input decks of all building cases, scenario definitions, protocol definitions, processed reference hazard
maps, saved predictions of every predictor (main seed), per-instance metric records and statistics, and the conversion,
evaluation, statistics and figure scripts. Total about 880 MB (522 files). Raw FDS slice files are available from the
corresponding author on request. Repository: https://github.com/kdh6126/fire-hazard-surrogate-benchmark (code MIT, data CC BY 4.0).


* `fds_inputs/` FDS 6 input decks. `building_open/` and `building_closed/` are the 26 fire cases of the two houses
  (Duplex, FZK-Haus) with interior doors open / closed; `building_v3_open/` and `building_v3_closed/` the 32 fire cases of
  the two further buildings (KIT Institute, KIT Smiley West); `hrr_extension/` the 26 house cases at HRRPUA 250 and
  2000 kW/m2; `t300_extension/` the 26 house cases run to 300 s; `mesh_sensitivity/` the 0.167 and 0.125 m re-runs;
  `soot_yield/` the soot-yield re-runs; `fsri/` the UL/FSRI compartment benchmark decks. Run with `fds <deck>`.
* `scenarios/conditions_v2.json`, `conditions_v3.json` and `conditions_ext.json` fire room, position, floor, HRRPUA, slice
  heights and evaluation grid of every case; `geom_audit_v2.json` and `geom_audit_v3.json` the IFC-to-voxel conversion
  audits (door/window states, wall thickness, connectivity). The IFC models themselves are public (buildingSMART Duplex,
  KIT FZK-Haus, Institute and Smiley West) and are not redistributed.
* `splits/protocols.json` the fixed evaluation protocols (interpolation parity, leave-room-out folds by sorted room index,
  time block, evaluation grids, thresholds).
* `hazard_maps/<case>.npz` reference head-height soot fields of every floor and frame, block-averaged to the evaluation grid.
* `predictions/` continuous predictions (float16) of every predictor for seed 0, with per-instance metadata, for the main
  open- and closed-door families of all four buildings, the 300 s runs and the geometry-channel ablation
  (`<family>_seed0_k0.3_<building>_<protocol>_f<fold>.npz`) and for the heat-release-rate extension (`hrr_seed0_*.npz`).
  Each file holds one array per predictor (frames x rows x columns), the reference field `G` and a JSON `meta` list
  (condition, room, floor, frame index, normalized time) in the same frame order.
* `results/` per-instance metric records (`<family>_seed<s>_k0.3.json`, `hrr_seed<s>.json`, `xbuild*_seed<s>.json`,
  `geo_<family>_seed<s>.json`), the statistics JSON behind every table and figure (`stats_<family>_k0.3.json`,
  `stats_hrr.json`, `stats_t300_k0.3.json`, `stats_xbuild.json`; `stats_seedavg.json` and `stats_runner17.json` for the
  simulator corpus), the FSRI comparison (`fsri_fds_validation.json`, `fsri_summary.json`), the grid study
  (`mesh_bim.json`, `mesh_convergence3.json`), the soot-yield check, the input-perturbation sensitivity (`sens_d0_w_seed<s>.json`)
  and the repeated-subsampling density analysis (`density_repeat.json`).
* `code/` conversion (`bim_family_v2_gen.py`, `bim_family_v3_gen.py` for the two further buildings, `bim_family_v3_ext.py`
  for the HRR / 300 s extensions, `bim_geom_audit.py`), evaluation (`bim_family_eval2.py --family open|closed|open3|closed3|t300`,
  `bim_family_hrr_ext.py`, `bim_family_geo2.py`, cross-building test `bim_family_xbuild.py`), statistics (`analyze_bim2.py`, run-length diagnostics `fig_bim2_t300.py`), figures and the corpus scripts. Python 3.12, numpy, scipy, torch (CPU), scikit-learn, ifcopenshell, trimesh.
Raw FDS slice files (about 1 GB per family) are available from the corresponding author. The simulator-corpus FDS decks
and slices (tunnel, warehouse, gas leak; several hundred gigabytes) are likewise available on request and are not part of
this package; only their scripts and statistics are.

## Layout and reproduction

The scripts were run from a project root with the layout below; the package stores the same files under shorter names.
To run a script, recreate the layout (or symlink the package folders to these paths) and run it from the project root.

| package folder | project path the scripts expect |
|---|---|
| `fds_inputs/building_open`, `building_closed` | `datasets/bim_fds/family_v2/open/<Building>/`, `.../closed/<Building>/` |
| `fds_inputs/building_v3_open`, `building_v3_closed` | `datasets/bim_fds/family_v3/open/<Building>/`, `.../closed/<Building>/` |
| `fds_inputs/hrr_extension`, `t300_extension` | `datasets/bim_fds/family_v3/hrr/<Building>/`, `.../t300/<Building>/` |
| `fds_inputs/mesh_sensitivity`, `soot_yield` | `datasets/bim_fds/sens/mesh/`, `datasets/bim_fds/sens/soot_v2/` |
| `fds_inputs/fsri` | `datasets/fsri_val/fds_decks/` |
| `scenarios/conditions_v2.json`, `conditions_v3.json`, `conditions_ext.json` | `datasets/bim_fds/family_v2/`, `family_v3/`, `family_v3/` |
| `results/`, `predictions/` | `validation/bim2/`, `validation/bim2/pred/` |
| `code/` | `code/` |

Steps, in order (each step can be skipped when its outputs are taken from the package):

1. Geometry and decks. `python code/bim_family_v2_gen.py` (two houses), `python code/bim_family_v3_gen.py` (two further
   buildings), `python code/bim_family_v3_ext.py` (HRR and 300 s extensions); `python code/bim_geom_audit.py` writes the
   conversion audit (Tables 2 and 3). The public IFC models must be placed in `datasets/bim_fds/ifc/` first.
2. Reference solutions. `fds <deck>.fds` in each case folder (FDS 6.10.1; 8 threads for the houses, 6 for the larger
   buildings). The evaluation scripts read the raw slice files (`*.sf`) through `code/fds_slice.py`; the processed
   head-height fields in `hazard_maps/` are the block-averaged result of that step and are what every metric is scored
   against.
3. Training and prediction. `python code/bim_family_eval2.py --family open --seed 0` (and `--seed 1`, `2`; families
   `closed`, `open3`, `closed3`, `t300`, with `--models Institute,SmileyWest` for `open3`/`closed3`) writes
   `validation/bim2/<family>_seed<s>_k0.3.json` and `validation/bim2/pred/...npz`. `python code/bim_family_hrr_ext.py`
   (HRR extrapolation), `python code/bim_family_geo2.py --family open|open3` (geometry channels) and
   `python code/bim_family_xbuild.py` (cross-building test) write the corresponding JSON files.
4. Statistics. `python code/analyze_bim2.py --family open` (and the other families) writes
   `validation/bim2/stats_<family>_k0.3.json`: condition-macro IoU, per-room scores, paired Wilcoxon tests with
   room-cluster bootstrap CIs, threshold sweep, disagreement indicator and boundary error. These files are the source of
   Tables 8 to 10 and of every number quoted in Sections 5.2 to 5.4.
5. Figures. `python code/fig_bim2_results.py --family open|open3`, `python code/fig_bim2_hrr.py`,
   `python code/fig_bim2_t300.py`, `python code/fig_geom_v2.py`, `python code/fig_geom_v3.py` write the figures of
   Sections 3.1 and 5.2 to 5.4 to `docs/JBE/revision/figs/`.
6. Reference checks. `python code/mesh_bim_check.py` (building grid study, Section 5.4, `results/mesh_bim.json`; the corpus three-level study of Table 5 is `results/mesh_convergence3.json`), `python code/soot_yield_check.py`
   (soot-yield study), `python code/fsri_validate.py` (UL/FSRI comparison, Table 6 and Figure 5; the FSRI experimental
   CSV files are downloaded from the FSRI repository cited in the paper into `datasets/ext_real_fsri/`).
7. Simulator corpus. `code/research_runner.py`, `research_runner16_d0.py`, `research_runner17.py`,
   `research_density_repeat.py`, `train_cnn.py`, `train_surrogate.py`, `iou_eval_all.py` and `analyze_seedavg.py` are the
   corpus scripts (Table 7, Figure 9); they need the corpus slices, available on request.

Seeds are fixed inside the scripts (training seeds 0, 1, 2; bootstrap seed 0). Results were obtained with Python 3.12.9,
numpy 2.3, scipy 1.16, torch 2.11 (CPU), scikit-learn 1.8, ifcopenshell 0.8 and trimesh 4.12 under WSL2 (Ubuntu) on Windows 11.

## License

Code (`code/`): MIT (see LICENSE). Data (FDS input decks, scenario and protocol definitions, hazard maps, predictions,
results): CC BY 4.0. The UL/FSRI experimental data and the public IFC models are not redistributed and remain under the
terms of their original providers.
