# Deep Networks as Radiological Observers

Code, notebook and results for the article

> Alam, R., Sayeed, M. S., & Abdul Razak, S. F. *Deep Networks as Radiological Observers: Machine Psychophysics of Pneumonia and Lung-Opacity Classifiers Across Chest Radiograph Cohorts.*

The study treats each trained pneumonia or lung-opacity classifier as an observer in a psychophysics experiment. Synthetic opacities of controlled size, density, shape and position are added to unseen normal chest radiographs with a Beer-Lambert model, and forced-choice detection is measured. The design covers 48 models: 8 configurations from 7 architecture families (DenseNet-121 appears with ImageNet and with CheXpert weights) × 2 training cohorts (pediatric Kermany, adult RSNA) × 3 seeds. Every model is tested on both cohorts and on an external cohort drawn from the official training partition of VinDr-CXR, which was never used for training.

## Main findings

| Finding | Value |
|---|---|
| In-domain AUC of seed ensembles | 0.972 to 0.986 |
| VinDr AUC, Kermany-trained / RSNA-trained | 0.795 to 0.882 / 0.889 to 0.949 |
| Focal opacities detected by Kermany-trained networks (median best PC) | 0.53 to 0.54 (chance 0.50) |
| Training cohort's share of the total sum of squares of PSI (partial η² 0.92) | 67%; same direction in 8 of 8 configurations |
| PSI on 100 normal VinDr radiographs vs VinDr AUC on separate images, RSNA-trained (Spearman ρ, 95% CI with configurations resampled) | 0.74 [0.29, 0.94], exact permutation p = 0.005; not significantly better than in-domain AUC |
| Same, Kermany-trained; false-positive rate on the same normals | 0.36 [−0.14, 0.72]; 0.55 [0.26, 0.70] |
| Real (smooth density) vs matched synthetic opacities, concordance within training × background cohort | 0.92 to 0.93 (0.96 pooled) |
| Real minus synthetic-twin PC at the measured density: smooth (σ = 6 px) / texture kept (σ = 1.5 px) | 0.021 [0.016, 0.026] / 0.055 [0.049, 0.061] |
| Most detectable lesion size: networks / location-known CHO / searching CHO (hemithorax widths) | 0.5 to 0.7 / 0.15 to 0.35 / 0.15 to 0.25 |
| Above-chance AUC lost when the annotated box is replaced with normal anatomy | 10% to 41% |

See `results/RESULTS_SUMMARY.md` for the full list, `results/revision/` for the configuration-level (cluster-aware) re-analysis and `results/final_checks/` for the final robustness and validation analyses (supplementary Tables S20 to S29).

## Repository layout

```
PneumoPsychophysics_Notebook.ipynb   Colab notebook that runs the whole study (training, evaluation, psychophysics, analysis)
_build/                          Source of the notebook: part1_setup.py ... part10_report.py and build_notebook.py;
                                 part11_revision_stats.py and part12_revision_figures.py (revision analyses, run locally);
                                 part13 to part17 (final checks on the Drive cache and the trained models, see below)
results/tables/                  All tables (CSV and LaTeX), including per-run data (S_*.csv)
results/figures/                 All figures (PNG at 600 dpi and PDF)
results/*.json, *.md             Captions, results summary and the reproducibility manifest (versions, seeds, settings)
results/revision/                Cluster-aware statistics R1-R6 (configuration as the unit of inference)
results/final_checks/            Final checks F1-F7 (geometry, PSI stability, clustered real-twin agreement, regret intervals,
                                 three-background ANOVA, lesion shape, configuration PSI intervals), H1 exact-hash audit,
                                 models/M1-M5 (searching CHO, texture-preserving transplants, age vs site, cohort counts)
results/figures_manuscript/      The six figures of the manuscript
caches/                          Real-lesion inputs used by the removal and transplant experiments
```

The notebook is generated from `_build/`; after editing a part, rebuild it with

```
python _build/build_notebook.py
```

## Data

The radiographs are public but are not redistributed here. Download them from Kaggle under each dataset's own terms:

- Chest X-Ray Images (Pneumonia), pediatric (Kermany et al., 2018): https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- RSNA Pneumonia Detection Challenge, adult (Shih et al., 2019): https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge
- VinBigData Chest X-ray Abnormalities Detection, VinDr-CXR (Nguyen et al., 2022): reader-level labels from https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection and images from the 256 × 256 PNG conversion https://www.kaggle.com/datasets/xhlulu/vinbigdata-chest-xray-resized-png-256x256

Dataset DOIs: Kermany Mendeley Data v2, https://doi.org/10.17632/rscbjbr9sj.2 (the Kaggle copy cites this version; CC BY 4.0); VinDr-CXR on PhysioNet, https://doi.org/10.13026/3akn-b287.

The two competition datasets require accepting the competition rules on Kaggle before the API can download them.

## Running the study

1. Open `PneumoPsychophysics_Notebook.ipynb` in Google Colab and select a GPU runtime (a T4 is enough).
2. Put your Kaggle API token (`kaggle.json`) in `MyDrive/` or in the project folder on Google Drive. The notebook mounts Drive and downloads the data. Never commit `kaggle.json`.
3. Choose a profile in the setup cell: `PROFILE = "smoke"` (minutes, checks the pipeline), `"lite"` or `"full"` (the setting used in the article).
4. Run all cells. Models, predictions and stimulus caches are written to Drive, so an interrupted run resumes where it stopped.

The analysis cells (parts 8 to 10) can be rerun without a GPU from the cached predictions; they regenerate every table and figure in `results/`. The revision analyses run on a CPU from those tables:

```
python _build/part11_revision_stats.py results/tables results/revision
python _build/part12_revision_figures.py results results/revision results/figures_manuscript results/final_checks
```

The final checks read the Drive folder written by the notebook (`<drive>` below, holding `cache/`, `psy/`, `real/`, `preds/` and `runs/`). Parts 13, 15, 16 and 17 need only the cached scores; part 14 reloads the 48 trained models and runs on a CPU (about three hours), executing the notebook script `full_run.py` (the notebook exported as a script) up to the cached stimuli:

```
python -I part13_final_checks.py <drive> results/tables results/final_checks
python -I part15_hash_audit.py <drive> results/final_checks
python -I -X utf8 part14_final_models.py full_run.py results/final_checks/models    # run from the folder that holds <drive>
python -I part16_texture_agreement.py <drive> results/final_checks/models results/final_checks/models
python -I -X utf8 part17_cd_figure_data.py <drive> results/tables results/final_checks
```

Part 17 recomputes the psychometric functions and contrast-detail curves of the seed-ensembled observers with the notebook's own code, checks them against `T12_psychophysical_thresholds.csv` and `S_model_cd_shape.csv` (no mismatch), and writes `F8_*.csv`, from which part 12 draws manuscript Figure 3. These files are included, so part 12 runs without the Drive folder.

The texture-preserving scores of part 14 (`results/final_checks/models/tex_*.npz`) are included, so part 16 runs without reloading the models.

## Reproducibility

- Seeds 0, 1 and 2 for every configuration and training cohort; data splits and samples use seed 2026; cuDNN deterministic mode.
- CPU latency: median of 60 timed single-image forward passes after 10 warm-up passes (FP32, two threads) on the Colab virtual-machine CPU.
- Exact library versions, architectures, augmentation and psychophysics settings are recorded in `results/reproducibility_manifest.json`.
- Training: AdamW (learning rate 1e-4, weight decay 0.01), batch size 32, one warm-up epoch with cosine decay, class-weighted binary cross-entropy, early stopping on validation AUC (6 to 20 epochs, patience 5).
- Model checkpoints are not stored in this repository because of their size.

## Citation

If you use this code, please cite the article (see `CITATION.cff`). Citation details will be updated after publication.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their original licenses and terms of use.

## Contact

Corresponding author: Md. Shohel Sayeed, Faculty of Information Science and Technology, Multimedia University, Malaysia (shohel.sayeed@mmu.edu.my).
