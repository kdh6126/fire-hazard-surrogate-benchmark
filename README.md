# CFD-grounded spatial benchmark for fire-hazard surrogates — data & code

Sample data and code supporting the manuscript:
**"A CFD-grounded spatial benchmark for fire-hazard surrogates: intersection-over-union
evaluation, condition extrapolation, and external bias quantification"**
(submitted to *Engineering Applications of Computational Fluid Mechanics*).

> **This is a representative sample subset.** The full FDS field outputs
> (~1 GB of `.sf` slice data) and additional cases are available from the
> corresponding author **upon reasonable request**.

## Contents
- `code/`       — analysis, training, evaluation, and figure scripts (Python).
- `fds_decks/`  — FDS input decks (`.fds`) for the tunnel, warehouse, gas-leak,
                  FSRI-compartment, and BIM cases (our own decks).
- `scenarios/`  — scenario/condition definitions (`scenarios.json`) per family.
- `results/`    — result JSON files that back the tables and figures
                  (e.g. `hero_condmacro.json`, `contrib_winrate_uncert.json`,
                  `density_fire.json`, `fsri_fds_validation.json`, `mesh_convergence.json`).

## Reproducing the main results
1. Reference fields are produced with **Fire Dynamics Simulator (FDS) 6.10.1**
   from the decks in `fds_decks/`.
2. Surrogates and metrics are computed with the Python scripts in `code/`
   (key entry points: `research_runner11.py`/`research_runner13.py` for the
   condition-macro hero metrics, `research_runner12.py` for the density sweep,
   `research_runner14.py` for the win-rate and branch-disagreement analysis,
   `fsri_validate.py` for the FSRI comparison).
3. Environment: Python 3, `numpy`, `torch` (CPU), `scikit-learn`, `matplotlib`.

## Third-party data (not redistributed here — see original sources)
- **UL/FSRI 2018 Compartment Fire Experimental Data** — Willi, Madrzykowski,
  McKinnon, Dow (2021), Zenodo, doi:10.5281/zenodo.5703475
  (https://github.com/ulfsri/fsri-compartments-2018).
- **BIM/IFC building models** (FZK-Haus, Duplex) — public example IFC models;
  obtain from their original providers.

## Tools used
- Fire Dynamics Simulator (FDS) 6.10.1 (NIST).
- Python (numpy, torch, scikit-learn, matplotlib), ifcopenshell/trimesh for the
  BIM-to-FDS voxelization.
- **Generative AI disclosure:** Claude (Anthropic) was used to assist with
  drafting/editing text, generating and debugging analysis code, and producing
  figures. The authors reviewed and edited all content and take full
  responsibility for it.

## License
- Code: MIT (see `LICENSE`).
- Data (decks, scenarios, results): CC BY 4.0.

## Contact
Requests for the full field-output data or additional cases: corresponding author.
