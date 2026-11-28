# Results (phases 3-5)

Phase 1 and Phase 2 results are kept in their own folders
([`phase1_biscuit_microstructure/results/`](../phase1_biscuit_microstructure/results/),
[`phase2_multi_condition_experiments/results/`](../phase2_multi_condition_experiments/results/)).

## Final model

| File | Content |
|---|---|
| `<product>/consensus_lopo_raghav_to_shashwat.csv`, `<product>/consensus_lopo_shashwat_to_raghav.csv` | Per-photograph predictions of the final model when trained on one phone and tested on the other (the basis of all final accuracies) |
| `consensus_summary.json` | Summary of the final model |
| `deploy_models.json`, `app_mode_lopo.json` | Settings and checks of the models used by the web app |
| `report_numbers/` | Numbers used in the report (per-class accuracy, tables), computed from the files above |

## Development experiments

| File | Content |
|---|---|
| `<product>/frozen_screen.csv` | Frozen encoders compared |
| `<product>/frozen_scales.csv`, `multizoom.csv`, `frozen_zoom.csv` | Multi-scale views and zoom levels |
| `<product>/frozen_variants.csv`, `frozen_heads.csv`, `frozen_da.csv` | Input normalisation, classifier heads, feature standardisation |
| `<product>/lopo_grid.csv`, `lopo_wide.csv`, `lopo_summary.json` | Views, standardisation and regularisation measured on a phone not used for training |
| `<product>/frozen_combined*.csv`, `finalists*.json`, `final_model.json`, `final_test_preds.csv`, `consensus_seen_test.csv` | Models trained on the combined dataset, evaluated on the held-out time blocks |
| `<product>/finetune/` | Settings and training curves of the fine-tuned networks |
| `<product>/robustness.csv` | Accuracy under blur, darkening, noise, JPEG compression and lower resolution |
| `<product>/capture_baseline.csv`, `dataset_analysis/` | Capture statistics and dataset counts |
| `independent_eval*` | Re-evaluation from the raw photographs with separately written code |

Recompute the final per-class accuracies with `python phase3_adidas_real_vs_fake/evaluate.py` and
`python phase4_jockey_real_vs_fake/evaluate.py`.
