# Manuscript versions

| Version | Folder | Venue | Status |
|---|---|---|---|
| V6 | `V6_TVT_submission/` | IEEE Transactions on Vehicular Technology, submitted 2026-11-10 | Not sent out for review |
| V7 | `V7_VehComm_submission/` | Vehicular Communications (Elsevier) | Prepared 2026-11-28; adds classifier tiers trained on DAIR-V2X-C and nuScenes, the inference-limit result, and simulations with the measured tiers |

Each folder holds the LaTeX source (`main.tex`, `references.bib`, figures) and the compiled PDF.
Compile with `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
V6 uses `IEEEtran`; V7 uses Elsevier's `elsarticle` (in TeX Live).
