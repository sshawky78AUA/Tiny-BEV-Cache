# Manuscript versions

| Version | Folder | Venue | Notes |
|---|---|---|---|
| V6 | `V6_TVT/` | IEEE Transactions on Vehicular Technology, submitted 2026-11-10 | Not sent out for review |
| V7 | `V7/journal_VehComm/` | Vehicular Communications (Elsevier) | Adds classifier tiers trained on DAIR-V2X-C and nuScenes, the inference-limit result, and simulations with the measured tiers |
| V7 | `V7/conference_CISS/` | CISS (Johns Hopkins), 6-page IEEE conference format | Conference version of V7: model, main results, and the real-data evaluation |

Each folder holds the LaTeX source and the compiled PDF.
Compile with `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
V6 and the CISS version use `IEEEtran`; the journal version uses Elsevier's `elsarticle` (in TeX Live).
Each folder can also be uploaded to Overleaf as a zip (New Project > Upload Project).
