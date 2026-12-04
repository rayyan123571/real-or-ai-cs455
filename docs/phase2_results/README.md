# Phase 2 results

Numbers behind the Phase 2 report. Stage A files come from the Colab runs saved in the team's
`RealOrAI-CS455/outputs` folder on Google Drive (27–28 November 2026).

| Path | Contents |
|---|---|
| `runs/<model>_history.csv` | per-epoch learning rate, training and validation loss, accuracy and ROC-AUC (from `outputs/runs/<model>/history.csv`) |
| `eval/<model>.json` | test-set metrics, confusion matrices, per-generator recall and degradation results (summarised from `outputs/eval/<model>/metrics.json`; `M5_clip_linear_mixed.json` is the full file) |
| `comparison.csv` | model comparison table (`outputs/eval/_comparison/comparison.csv`) |
| `exp/all_results.csv` | the eight experiment suites (`outputs/experiments/<suite>/results.csv`) |
| `tuning.csv` | completed Optuna trials (`outputs/tuning/efficientnet_b0/trials/*/summary.json`) |
| `stageB_head_curve.csv` | training loss and validation accuracy of the deployed Stage B head, from retraining it on the saved features (identical weights) |
| `stageB_degradation.csv` | deployed detector under JPEG, downscaling, blur and noise on 300 held-out test images |

Stage B test results are in `MODERN_MODEL.md` and `modern_head_report.json` (same folder above).
