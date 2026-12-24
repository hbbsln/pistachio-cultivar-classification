# Hybrid CNN–Classifier Models for Pistachio Cultivar Classification: Statistical Benchmarking and External Validation

Code, data splits and results for the manuscript

> Talan T., Aslan H. *Hybrid CNN–Classifier Models for Pistachio Cultivar Classification: Statistical Benchmarking and External Validation.* Submitted to *Journal of Food Measurement and Characterization* (revised version).

The study classifies the Siirt and Kirmizi pistachio cultivars with hybrid models that combine features of frozen ImageNet CNNs (ResNet50, EfficientNetB0, MobileNetV2) with classical classifiers (SVM, RF, KNN). It compares RGB and grayscale inputs, RGB–grayscale fusion, validation-based weighted multi-CNN fusion, hand-crafted baselines (HOG, LBP) and end-to-end fine-tuned CNNs. In the revised version, all models are also tested on 300 independently purchased and photographed nuts (`external_set/`), with label-free colour calibration, few-shot adaptation and a mixed-cultivar control set.

## Key point: near-duplicate images

The public Pistachio Image Dataset contains **115 pairs (230 images, 10.7 %) of visually identical images** with different file names and hashes. With an image-level split, identical copies fall into both training and test sets. All experiments in this repository therefore use **group-aware splits**: the two copies of a pair are always in the same subset. The list of pairs is in `results_v5_1/splits/near_duplicate_pairs.csv`.

## Repository structure

```
pistachio_classification_torch_v5_1.ipynb          Main analysis (all experiments on the public dataset)
pistachio_v5_1_addon_robustness_cost.ipynb         Robustness to acquisition changes and training cost (first revision)
pistachio_v5_1_addon2_revision2.ipynb              Robustness incl. augmented hybrid, occluder check, external test
pistachio_v5_1_addon3_colour_calibration.ipynb     External test with label-free colour calibration
pistachio_v5_1_addon4_fewshot_adaptation.ipynb     Few-shot adaptation with labelled new nuts
pistachio_v5_1_addon5_control_set.ipynb            Mixed-cultivar control set
scripts/
  revision2_extra_analyses.py                      Near-duplicate inspection, group-level bootstrap/McNemar,
                                                   cluster bootstrap of robustness, caliper summary (CPU, ~1 min)
supplementary/
  pistachio_classification_torch_v5_image_level.ipynb   Image-level split, only for Table 5
figures_manuscript/
  make_schematic_figures.py                        Draws Fig. 1 (workflow) and Supplementary Fig. S1 (CNN blocks)
external_set/
  external_set_metadata.csv                        600 nut images of the main new set (cultivar, photo group, lighting, nut id, scale)
  control_metadata.csv, white_bg_metadata.csv, touching_metadata.csv
  caliper_measurements_KR_ST.xlsx                  Length, width, thickness of the 300 new nuts
  caliper_lengths_control_set.xlsx                 Lengths of the 36 control-set nuts
  tools/seg.py, tools/crop.py                      Nut detection and cropping used to build the image set
  (images: see "Independently collected nuts" below)
results_v5_1/
  splits/        file list, duplicate groups, near-duplicate pairs, split indices (5 seeds), CV fold membership
  tables/        all result tables (CSV) and raw per-run results
  figures/       all result figures (300 dpi)
  predictions/   per-image test predictions of every model and seed; per-image attribution scores
  addon/         robustness and training-cost results (first revision)
  addon2/ ... addon5/   results of the second-revision notebooks
  environment.json, summary_for_manuscript.json
run_logs/        HTML exports of the executed notebooks (outputs of the reported runs)
```

## Data

Pistachio Image Dataset (Özkan et al., 2021): <https://www.kaggle.com/datasets/muratkokludataset/pistachio-image-dataset>
2,148 RGB images (600 × 600), Kirmizi 1,232, Siirt 916. Download it and set `CONFIG['data_dir']` in the first code cell of the main notebook to the folder that contains the two class folders. Files are read in sorted order, so the split indices in `results_v5_1/splits/split_indices.csv` are reproduced exactly.

## Independently collected nuts

About 500 g each of in-shell, unroasted, unsalted Siirt and Kirmizi pistachios were bought as separate products from separate sacks at a nut wholesaler in Gaziantep, Türkiye (December 2026); cultivar names are those of the seller. 150 nuts per cultivar were measured with a digital caliper and photographed in groups of six on black felt with a smartphone (Xiaomi 13T), under daylight and lamp light. Each nut was cropped to 600 × 600 pixels at a common scale (derived from the caliper lengths) with the background set to black (`masked/`) or kept (`raw/`). A control set has three Kirmizi and three Siirt nuts in each photograph (36 nuts, 72 images). Two small extra sets (white paper, touching nuts) are described in the Supplementary Material.

The cropped images (`external_set/masked`, `raw`, `control`, `white_bg`, `touching`) are provided as `external_set_images.zip` in the GitHub Release of this repository. Unzip it into `external_set/` before running add-ons 2–5.

## How to run

```bash
pip install -r requirements.txt
```

1. Run `pistachio_classification_torch_v5_1.ipynb` from top to bottom. It writes everything to `results_v5_1/`.
   Approximate runtime on an NVIDIA RTX 3050 Laptop GPU: 2–3 h (about half of it end-to-end fine-tuning; it can be switched off with `CONFIG['run_finetune'] = False`).
2. Run `pistachio_v5_1_addon_robustness_cost.ipynb` (15–20 min). It reuses the features, splits and checkpoints of step 1 and writes to `results_v5_1/addon/`.
3. Optional: `supplementary/pistachio_classification_torch_v5_image_level.ipynb` reproduces the image-level results in Table 5.
4. Second revision: unzip the external images into `external_set/` and run add-ons 2, 3, 4 and 5 in this order (each 5–30 min on the same GPU). They reuse the features, splits and checkpoints of step 1 and write to `results_v5_1/addon2` … `addon5`.
5. `python scripts/revision2_extra_analyses.py` writes the additional statistics to `results_v5_1/revision2/`.

Reported run: Python 3.10.19, PyTorch 2.5.1 (CUDA 12.1), torchvision 0.20.1, scikit-learn 1.7.2, Windows, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB). See `results_v5_1/environment.json`.

## Evaluation protocol

* Near-duplicate grouping: cosine similarity ≥ 0.99 of MobileNetV2 features (confirmed with EfficientNetB0 features and pixel differences).
* Group-aware stratified 70/15/15 split, five seeds (42, 0, 123, 7, 2025).
* 5 × 5 repeated stratified group cross-validation on the training + validation set of seed 42; the seed-42 test set is never used for selection or tuning.
* Scaler, PCA (95 % variance), fusion weights and classifiers are fitted on training data only; fusion decisions use validation data only.
* Statistics: corrected resampled t-test (Nadeau & Bengio, 2003) and exact McNemar tests, Holm correction. Bootstrap CIs and McNemar tests are also given with duplicate groups as the unit; robustness differences use a cluster bootstrap over duplicate groups and seeds.
* External test: the two images (daylight, lamp) of a nut form one unit for CIs and McNemar tests; few-shot draws are made by photo group, so no nut or photo group is in both training and test data.

## Where to find each table and figure of the manuscript (revised version)

| Manuscript | File(s) |
|---|---|
| Fig. 1 | `figures_manuscript/` |
| Fig. 2 | `results_v5_1/figures/fig_samples_masks.png` |
| Fig. 3 | `results_v5_1/figures/fig_near_duplicate_groups.png` |
| Fig. 4 | `results_v5_1/figures/fig_cv_all18_boxplot.png` |
| Fig. 5 | `results_v5_1/figures/fig_pairwise_stats_heatmap.png` |
| Fig. 6 | `results_v5_1/figures/fig_roc_pr_best_models.png` |
| Fig. 7 | `results_v5_1/figures/fig_split_consistency.png` |
| Fig. 8 | `results_v5_1/figures/fig_learning_curve.png` |
| Fig. 9 | `results_v5_1/figures/fig_rgb_gray_fusion.png` |
| Fig. 10 | `results_v5_1/figures/fig_fusion_tau_sensitivity.png` |
| Fig. 11 | `results_v5_1/figures/fig_multicnn_fusion_strategies.png` |
| Fig. 12 | `results_v5_1/addon/fig_perturbation_examples.png` |
| Fig. 13 | `results_v5_1/addon2/fig_robustness_matched.png` |
| Fig. 14, Fig. 15 | `results_v5_1/figures/fig_xai_examples.png`, `fig_xai_quantitative.png` |
| Fig. 16 | `results_v5_1/figures/fig_shap_pca_components.png` |
| Fig. 17 | `results_v5_1/addon2/fig_external_examples.png` |
| Fig. 18 | `results_v5_1/addon4/fig_fewshot_adaptation.png` |
| Table 2 | `tables/table_cultivar_morphology.csv` |
| Table 3 | `tables/table_computational_cost.csv`, `tables/table_pca_dimensions.csv` |
| Table 5 | `tables/table_cv_all18_summary.csv`, `tables/table_holdout_test_all18_mean_sd.csv` (group-aware); `run_logs/supplementary_v5_image_level_executed.html` (image-level) |
| Table 6 | `tables/table_cv_all18_summary.csv`, `tables/table_holdout_test_all18_mean_sd.csv` |
| Table 7 | `tables/table_stats_corrected_ttest_all_families.csv` |
| Table 8 | `tables/table_selected_model_seed42_test_with_CI.csv`; group-level CIs: `scripts/revision2_extra_analyses.py` |
| Table 9 | `tables/table_rgb_gray_fusion_mean_sd.csv`, `tables/table_stats_rgb_gray_fusion_vs_rgb.csv` |
| Table 10 | `tables/table_multicnn_fusion_summary.csv`, `tables/table_multicnn_fusion_weights_and_selection.csv` |
| Table 11 | `tables/table_finetuned_cnns_mean_sd.csv`, `tables/table_handcrafted_baselines_mean_sd.csv`, `tables/table_augmentation_selected_model.csv` |
| Table 12 | `tables/table_mcnemar_selected_vs_finetuned.csv` |
| Table 13 | `addon2/table_robustness_matched_summary.csv` |
| Table 14 | `addon/table_training_cost.csv` |
| Table 15 | `tables/table_xai_quantitative.csv`, `addon2/table_occlusion_occluder_comparison.csv` |
| Table 16 | `external_set/caliper_measurements_KR_ST.xlsx`; summary: `scripts/revision2_extra_analyses.py` |
| Table 17 | `addon2/table_external_summary.csv`, `addon3/table_external_calibrated_summary.csv`, `addon4/table_fewshot_summary.csv`, `addon5/table_control_summary.csv` |
| Supplementary Figs. S1–S3, Tables S1–S2 | former Fig. 4, Fig. 7, Fig. 11, Table 11, Table 13 (see files above) |
| Supplementary Fig. S4, Tables S2–S3 | `scripts/revision2_extra_analyses.py` |
| Supplementary Figs. S5–S8, Tables S4–S7 | `addon2/` … `addon5/` |
| All metrics of all models | `tables/table_MASTER_all_experiments.csv`, `tables/raw_*.csv` |

## Citation

If you use this code or the duplicate list, please cite the article (citation will be added after publication) and the dataset:

Özkan, I. A., Köklü, M., & Saraçoğlu, R. (2021). Classification of pistachio species using improved k-NN classifier. *Progress in Nutrition*, 23(2), e2021044. https://doi.org/10.23751/pn.v23i2.9686

## License

Code: MIT License (see `LICENSE`). The public dataset is not redistributed here; see its Kaggle page for its terms. The images and measurements of the independently collected nuts (`external_set/`) were produced by the authors and are shared for research use.

## Contact

Tarık Talan (corresponding author) — tarik.talan@gibtu.edu.tr
