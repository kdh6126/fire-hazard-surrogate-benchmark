# CFD-grounded spatial benchmark for fire-hazard surrogates — data & code

Sample data and code supporting the manuscript:
**"A CFD-grounded spatial benchmark for fire-hazard surrogates: intersection-over-union
evaluation, condition extrapolation, and external bias quantification"**
(submitted to *Engineering Applications of Computational Fluid Mechanics*).

> **This is a representative sample subset.** The full FDS field outputs
> (~1 GB of `.sf` slice data), additional cases, and the analysis/figure code
> are available from the corresponding author **upon reasonable request**.

## Contents
- `fds_decks/`  — FDS input decks (`.fds`) for the tunnel, warehouse, gas-leak,
                  FSRI-compartment, and BIM cases (our own decks).
- `scenarios/`  — scenario/condition definitions (`scenarios.json`) per family.
- `results/`    — result JSON files that back the tables and figures
                  (e.g. `hero_condmacro.json`, `contrib_winrate_uncert.json`,
                  `density_fire.json`, `fsri_fds_validation.json`, `mesh_convergence.json`).

## Reproducing the main results
Reference fields are produced with **Fire Dynamics Simulator (FDS) 6.10.1** from
the decks in `fds_decks/`; the result JSON files in `results/` back the tables and
figures. The analysis, training, evaluation, and figure-generation code (Python:
numpy, torch, scikit-learn, matplotlib) is **available from the corresponding
author upon reasonable request**.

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
