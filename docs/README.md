# Documentation

| File / folder | Content |
|---|---|
| `FakeProductDetection_Sumit_Panel3.pdf` | Final project report (submitted version, with the signed certificate and declaration) |
| `abstract.md` | Abstract of the report |
| `figures/` | All figures used in the report |
| `report_source/` | Scripts that build the report: `make_assets.py` and `make_assets_ext.py` compute the figures and numbers from the saved results, `build_final.py` writes and compiles the LaTeX source, `fix_docx.ps1` cleans up the Word export, `p2_illum_plot.py` draws the Phase 2 illumination figure |
| `literature_notes.md` | Literature and background notes with verified sources |
| `project_understanding.md` | Initial analysis of the photographs and capture conditions |
| `results_log.md` | Chronological log of the experiments and decisions for phases 3-5 |

Rebuild the report (needs a LaTeX installation with `pdflatex`):

```powershell
python docs/report_source/make_assets.py
python docs/report_source/make_assets_ext.py
python docs/report_source/build_final.py
```
