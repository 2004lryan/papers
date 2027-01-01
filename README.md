# Test-set tuning and sample reuse in cross-domain spectroscopic classification — evaluation code

Evaluation code, checking tool, data preparation scripts and result tables for the manuscript

**"Test-set tuning and sample reuse inflate scores in cross-domain spectroscopic classification: An evaluation on 15 public datasets"**.

## What the paper does

Spectral models are applied to new years, instruments and sources. A cross-domain score depends on
which samples each component of the model has seen. The paper separates three quantities, each a
difference in macro-F1 on a held-out domain that is split at random into two exchanged halves:

| Quantity | Meaning | Main result (15 datasets, 95% interval) |
|---|---|---|
| `V` | inflation from choosing preprocessing and hyperparameters by the scores of the evaluated samples | 0.060 (0.042–0.078) for PLS-DA with 64 candidates |
| `U` | inflation from training the encoder on the evaluated samples with their labels | 0.178 (0.066–0.291) for an untuned CNN; median 0.070 |
| `G` | gain on unseen samples from seeing other samples of the domain | 0.099 (0.047–0.151) for the CNN |

The 15 public datasets (near-infrared, mid-infrared and Raman; 47 held-out domains) are listed in
`data/DATA.md`. Six datasets of an earlier analysis, one of them the authors' apple spectra, are
reported separately in Section S9 of the Supplementary Material.

## Checking tool

`code/exposure_audit.py` estimates `U` and `G` and their intervals from per-sample correctness and
gives a verdict against a margin of 0.02. It needs only NumPy, pandas and SciPy and can be used on its
own; `code/tests/test_exposure_audit.py` shows how it is called. It does not estimate `V`.

## Scripts and result tables by manuscript item

Scripts are in `code/`. Result tables are the workbooks in `04outputs/` with the same number.

| Manuscript item | Script | Result table |
|---|---|---|
| Data preparation, sample counts and duplicate checks (Section 2.1, Table 1, Section S1) | `107_new_dataset_inventory.py` | `107_…xlsx` |
| `U` and `G` of the CNN, equal-number replacement runs (Sections 2.2, 2.3, 3.2 and 3.3, Fig. 3a, Table 2, Table S3) | `108_reuse_main_test.py` | `108_…xlsx` |
| Five other encoders (Section 3.2, Fig. 3, Tables S6 and S7) | `115_encoder_families.py` | `115_…xlsx` |
| Training passes and sample number (Section S3.3, Table S5) | `110_inflation_source.py` | `110_…xlsx` |
| `V` of PLS-DA and SVM (Sections 2.4 and 3.4, Fig. 4, Tables S8 and S9) | `114_test_selection.py` | `114_…xlsx` |
| Method comparison with equal and unequal exposure (Sections 2.5 and 3.6, Fig. 5, Table 4, Tables S10 and S11) | `109_rank_flip_baselines.py` | `109_…xlsx` |
| Comparison after tuning the CNN (Section S6.2, Table S12) | `112_tuned_encoder_recheck.py` | `112_…xlsx` |
| Simulated tests of the checking tool (Sections 2.6 and S7, Table S13) | `106_exposure_audit_simulation.py` | `106_…xlsx` |
| Verdicts of the checking tool on the 15 datasets (Table S14) | `118_tool_on_datasets.py` | `118_…xlsx` |
| Equal-number replacement, multiplicity correction, pooling with the earlier datasets (Tables S4 and S20) | `113_swap_and_pooled.py` | `113_…xlsx` |
| Literature count (Sections 2.7 and 3.5, Table 3, Table S15) | `111_exposure_survey_counts.py` | see below |
| Earlier datasets: gain and inflation (Section S9.2, Tables S17 and S18) | `100_half_reuse_apple.py`, `101_exposure_dose_public.py`, `102_reuse_replicate.py`, `91_mango_half_unit.py` | `formal_seeds/100_retrain/100_…xlsx`, `101_…xlsx`, `102_…xlsx`, `91_…xlsx` |
| Earlier datasets: discriminative bands (Section S9.3, Table S19) | `103_band_permutation_public.py` | `103_…xlsx` |
| Within-year split and cross-year test for apple (Section S9.5) | `81_within_year_split.py` with `--recon --recon_bin 4 --tag bin512` | `81_…__bin512.xlsx` |
| Number macros and table bodies; English terms | `116_manuscript_numbers.py`, `119_english_terms.py`, `104_exposure_tables.py` | — |
| Figures | `117_manuscript_figures.py`, `105_exposure_figures.py` | — |

The judgments of individual papers in the literature count are still being verified by the authors
against the original articles; the input table and workbook of script 111 will be added after that.

**Language.** Code comments, worksheet names, column names and dataset keys are in Chinese.
`code/119_english_terms.py` maps the terms used in the tables to the English of the manuscript. The
dataset keys are

谷物 (wheat grain), 手持土壤 (handheld soil), 土壤中红外 (MIR soil), 瑞士土壤 (Swiss soil), 奥地利土壤 (Austrian soil),
巴西土壤 (Brazilian soil), 鸡胸肉 (chicken breast), 肉鸡部位 (broiler parts), 牛肉饼 (beef patties),
奶样 (milk), 小麦毒素 (wheat toxin), 木薯 (cassava), 松树 (pine needles), 汽油 (gasoline), 尿样 (urine).

Numbers such as “计划 9.20” in the comments refer to sections of the authors' analysis plan, in which
the rules were written down before each experiment.

## Running the analyses

1. Download the datasets (`data/DATA.md`) and run
   `python code/107_new_dataset_inventory.py --data_root <dir> --out_npz 04outputs/formal_seeds/107_new_datasets.npz`.
   The folder names expected under `<dir>` are in the docstring of the script.
2. Run scripts 108, 109, 110, 112, 114 and 115 with `--npz` pointing to that file, then once more with
   `--aggregate`. Scripts 108, 110, 112 and the neural networks of 115 need a GPU.
3. Run scripts 113 and 118, which only read stored results.

Scripts 113 and 118 and the `--aggregate` steps need the per-seed files written in step 2, which are not
in this repository because of their size; the workbooks contain the scores per held-out domain and seed.
`116_manuscript_numbers.py` writes into the LaTeX sources of the manuscript, which are not included.

## Scripts of the earlier six-dataset analysis

The scripts below belong to an earlier analysis of apple spectra and five public datasets. Several are
imported by the scripts above (`20`, `42`, `44`, `64`, `67`, `68`, `71`, `74`, `75`, `76`, `83`, `90`, `91`).
`98_rank_and_bounds.py` counts the ranks of the methods over two runs of that analysis.

| Analysis | Script(s) in `code/` |
|---|---|
| Preprocessing: crop to 590–1,001 nm, second-order Savitzky–Golay (15 points) on each instrument's native grid, cubic spline onto 229 bands (591–1,001 nm), SNV | `01preprocess.py` |
| Encoder arms on the apple designs, the checkpoint-only arm included | `64_leakage_controls.py` (with `protonet.py`, `encoders.py`, `44_budget_matched_control.py`) |
| Encoder families and route panel on the public datasets | `74_multi_encoder_leakage.py` (with `encoders.py`, `crossdataset_lib.py`, `fetch_datasets.py`) |
| Mixed-effects means, cluster bootstrap, sign tests, the two sensitivity analyses and changes of the first-ranked method | `75_leakage_generality_summary.py` |
| Hyperparameters selected on the held-out year | `76_target_tuning_leakage.py` (grids of `71_source_only_tuning.py`) |
| Method comparison across support-set sizes | `72_kscan_arms.py`, `71_source_only_tuning.py`, `65_domain_adaptation_baselines.py`, `22_cnn_resnet_baseline.py`, `42_ensemble_kshot.py` |
| Source-year hyperparameter selection and grid-edge check | `71_source_only_tuning.py`, `73_grid_edge_check.py` |
| Quality control and smoothing in spectral space | `66_sg_window_sensitivity.py` |
| Nine-route panel at fixed settings | `20_unified_singleface_kshot.py` |
| Labelled and unlabelled exposure on the public datasets: supervised, masked and contrastive self-supervised | `24_crossdataset_leakage.py`, `25_mixed_effects_leakage.py`, `31_leakage_decomposition.py`, `35_stronger_ssl_control.py`, `foundation_lib.py` |
| Diagnostics of the sufficient conditions on real embeddings | `28_g2_theory_diagnostic.py`, `29_g2_theory_validation.py` |
| Bundled comparison of shared and fold-restricted encoders | `05_meta_train.py`, `10_loeo_year_foldwise.py`, `23_reproducibility_multiseed.py`, `06_loeo_kshot.py`, `12_loeo_ablate_alpha.py` |
| Budget-matched control | `44_budget_matched_control.py` |
| Source-centroid fusion, fusion-weight scan, facet averaging | `12_loeo_ablate_alpha.py`, `17_alpha_sensitivity.py`, `15_face_ablation_50reps.py` |
| Negative controls | `24negctrl.py` |
| Label-noise curves and confident learning | `40_label_noise_robustness.py`, `41_confident_learning_audit.py` |
| Within-year band attribution | `70_band_attribution.py` |
| Random split within a year against the cross-year design, with a rebuild of the published pipeline | `81_within_year_split.py` |
| Scaling, wavelength selection and reuse of the selection score | `82_chemometric_paths.py` |
| Pooled baselines with labelled held-out samples in the training set | `83_symmetric_exposure.py` (iteration cap of the pooled support vector machine: `93_svm_cap_sensitivity.py`) |
| Checkpoint and encoder hyperparameters selected on the held-out domain | `85_checkpoint_paired.py`, `86_encoder_hparam_exposure.py` |
| Exposure contrast against the number of reference samples | `87_kcurve_occlusion.py` |
| Band occlusion of the source-only and exposed encoders | `87_kcurve_occlusion.py` |
| Supervised training of the encoder and unlabelled exposure on apple and kiwifruit | `88_supervised_unlabelled.py` |
| Robustness of the inference across data sets and seeds | `84_inference_robustness.py` |
| Repeated half splits and the unit of the half split | `89_repeated_half_split.py`, `91_mango_half_unit.py` (counts of the mango table: `94_mango_data_facts.py`) |
| A second origin task: growing region of mango | `90_mango_region_task.py` (counts of the mango table: `94_mango_data_facts.py`) |
| Per-class recalls, calibration, facet and anchor permutations, SNV idempotence | `19_perclass_f1_foldwise.py`, `26calibration.py`, `39_face_instrument_confound.py`, `43_snv_idempotency_audit.py` |
| Aggregation of the five-seed formal runs | `28aggregate_multiseed.py` |
| Figures of the earlier analysis; plotting helpers used by `117_manuscript_figures.py` | `67saa_figures.py` |
| Tables and number macros of the earlier analysis; helpers used by `116_manuscript_numbers.py` | `68si_tables.py`, `77_generality_tables.py`, `92_sx_tables.py` |

Shared modules: `protonet.py` (CNN encoder and prototypical network), `encoders.py` (the six encoder
families), `export_utils.py` (paths, seeds, statistics, result export), `crossdataset_lib.py` and
`foundation_lib.py` (public-dataset experiments). Tests are in `code/tests/`. The figure scripts run a
panel-alignment check from an external figure-QA toolkit (`audit_panel_alignment.py`, not redistributed
here); put that module on `PYTHONPATH` before running them.

## Data availability

All 15 public datasets and the five public datasets of the earlier analysis are available from their
original repositories; records, licenses and checksums are in `data/DATA.md`. No spectra are redistributed
here. The apple spectra were acquired by the authors and are available from the corresponding author on
request; the data cards in `docs/` describe them, with SHA-256 checksums.

## Getting the code

The code is in the `016apple-nir-crossyear/` folder of the papers repository
(<https://github.com/2004lryan/papers/tree/main/016apple-nir-crossyear>):

```bash
git clone https://github.com/2004lryan/papers.git
cd papers/016apple-nir-crossyear
```

## Environment

Python 3.13; `pip install -r requirements.txt`. Results are means over five fixed seeds (19810915,
20041210, 20060515, 2023, 2024).

## License

Code under MIT (see `LICENSE`). Each external dataset keeps its own license; cite the original
sources.
