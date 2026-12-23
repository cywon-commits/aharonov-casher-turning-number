# aharonov-casher-turning-number

Manuscript, data and code for

**Which part of the Aharonov-Casher phase is topological?**
Changyeon Won (Department of Physics, Kyung Hee University) — draft v0.1, not yet submitted.

## Claim

For a spin carried around a closed path in an electric field of fixed direction **Ê**, the operator σ·Ê is a
chiral symmetry and the spin holonomy factorizes exactly,

    (1/2) Tr U = (-1)^T⊥ · (1/2) Tr W ,

where T⊥ is the turning number of the path projected onto the plane normal to Ê and W carries no geometric
phase. The geometric part of the Aharonov-Casher phase is therefore πT⊥ (a Z2 invariant); the rest is
dynamical. A field whose direction follows the path (a tilted line charge) breaks the symmetry. The quantized
value is lost through Landau-Zener transitions with probability exp(-π k0 / κ⊥,max).

## Layout

| Path | Content |
|---|---|
| `manuscript/` | `main.tex` (REVTeX 4.2, PRB), `refs.bib`, `figures/`, `main.pdf`, `CHANGES.md` |
| `code/compute_data.py` | all numerical data (exact SU(2) products along the path) |
| `code/make_figures.py` | the five figures, from `data/` |
| `data/` | output of `compute_data.py` |

## Figures and data

| Figure | File | Data |
|---|---|---|
| 1 | `fig1_symmetry.pdf` | schematic, no data file |
| 2 | `fig2_curves.pdf` | `curves.csv`, `curves_shapes.json` |
| 3 | `fig3_tilt.pdf` | `tilt_phase.csv` |
| 4 | `fig4_crossover.pdf` | `lz_single.csv`, `lz_loops.csv` |
| 5 | `fig5_ring.pdf` | `ring_tilted.csv` |

## Reproduce

Python 3 with numpy, pandas and matplotlib.

    python code/compute_data.py     # about one minute
    python code/make_figures.py
    cd manuscript && latexmk -pdf main.tex

The computation is deterministic (no random numbers).

## Status

Draft. Open items are listed in `manuscript/CHANGES.md`; two references carry the key prefix `TODO-`
because their bibliographic data have not been checked against a registry.
