# Reference-value uncertainty in near-infrared fruit calibration

Code, intermediate result workbooks and the pre-registered statistical protocol for the
manuscript:

> **Within-fruit variability of reference soluble solids sets a ceiling on near-infrared
> calibration performance in apple**
> Panlin Li, Yuchang Li, Yutong Feng, Longjie Li, Ya Liu, Hua Huang\*
> Xinjiang Agricultural University · *manuscript in preparation*

---

## What this folder is for

Calibrations that predict fruit soluble solids content (SSC) or dry matter (DM) from
near-infrared spectra are judged by RMSEP and $R^2$ against a destructive reference
determination. That comparison carries a premise which is almost never examined: **that the
reference value is itself error-free.** It is not.

This folder lets you check every statistic in the paper against the released workbooks
without the raw data (except those of the cross-architecture replay in Supplementary S2.6,
whose intermediate products were not retained, so that replay can be repeated from the
scripts and seeds but not rechecked quantity by quantity), rerun the kiwifruit-side analyses
listed under *Reproducing* from the public data, and — more usefully — run the same
diagnostics on **your own** data:

| Deliverable | Where | What it answers |
|---|---|---|
| **Replicate design rule** | `code/93sscceiling_v18.py`, `code/A17designtable.py` | How many approximately independent spatial subsamples per specimen does a target $R^2$ require? |
| **Attenuation-ratio diagnostic** | `code/A4formal_v18.py`, `code/A5aggregate_v18.py` | Is your reported performance actually bound by reference-value variability? (parameter-free, falsifiable) |
| **Two-level grouped validation + audit** | `code/95splitleak_v18.py`, `code/A6formal_v18.py`, `code/A7datepos_v18.py` | Is your grouping level right — and is your "leakage" real, or an artefact of a target derived from the grouping variable? (the withdrawn day-level reading and its control test are §S4 and Fig. S1 of the Supplementary Material) |
| **Semi-synthetic degradation test** | `code/A9semisynth_v18.py`, `code/A10margin_v18.py` | Does reference noise degrade performance the way the theory predicts? (pre-registered) |

---

## Data availability

**The raw datasets are not redistributed here.** Three are used, with different statuses:

| Dataset | Role in the paper | Status |
|---|---|---|
| **Apple, 633 fruit × 5 destructive faces** (Xinjiang Agricultural University, 2025, three origins) | Reference-side variance components, attainable ceiling, design rule, attenuation diagnostic | **Internal, not previously published.** Not redistributed here: the holding institution's data policy does not permit public release. They may be requested from the corresponding author by email, and are shared at the institution's discretion. The statistics derived from them are in this folder. |
| **Kiwifruit NIR dry matter / SSC** (5,418 fruit and 11,982 spectra; 4,318 fruit scanned on 2–5 devices) | Instrument-side error budget, semi-synthetic degradation test | Public dataset (figshare, doi:10.6084/m9.figshare.21747983.v1) — obtain it from its original source and place it under `$HSI_DATA_ROOT/012_kiwifruit_nir_drymatter/`. |
| **DeepHS-Fruit time-series hyperspectral** (2023 five-species release) | Validation-protocol audit: the withdrawn acquisition-day reading and its controls (Supplementary S4) | Public dataset — obtain it from <https://github.com/cogsys-tuebingen/deephs_fruit> and place it under `$HSI_DATA_ROOT/003_deephs_fruit_hyperspectral/DeepHS-Fruit-2023-Datasets/`. |

What **is** released here: all analysis code except the one script named under *Layout*,
the result workbooks behind the paper's numbers (`outputs/*.xlsx`), the raw per-run records
(`outputs/*_raw.json`: the Formal apple main table and leakage controls, the Formal
supplementary runs, the terminal-date decomposition, the semi-synthetic experiment and the
fixed-predictor comparison behind the retraining term),
all figures, and the
pre-registered statistical protocol. `docs/claim_evidence_map.md` binds each claim to the
script and workbook table it comes from. The design table of Section 3.5 and the single-face
SD of Section 3.1, closed-form functions of stored variance components, are exported to
`outputs/A17designtable.xlsx`. The interval of the five-face ceiling in Section 3.1 is the
closed-form transform of the ICC interval, which `outputs/93sscceiling_v18.xlsx` stores rounded
to three decimals; `code/A17designtable.py` computes its endpoints from those rounded bounds
(table f of `outputs/A17designtable.xlsx`), and unrounded bounds could move them by one unit in
the third decimal. Dataset metadata are traceable to the data cards in `docs/` instead.

Table a of `outputs/93sscceiling_v18.xlsx`, the data-quality screen, gives the number of
flagged face readings and of fruit in each verdict category; the individual readings behind it
are apple data and stay with the authors. The workbook's other tables are as the analysis wrote
them.

Five further workbooks are release copies whose text, not numbers, differs from the files the
analysis wrote; every cell not listed here is unchanged:

| Workbook | Text changed for release |
|---|---|
| `A2forensicfix_v18.xlsx` | In two cells and in the names of tables a and b, internal finding labels are replaced by the protocol's check labels (V7, V8) or dropped. |
| `A8meta_v18.xlsx` | The raw-data path reads `$HSI_DATA_ROOT/001_apple_hyperspectral_multiyear/`; the companion manuscript that used a subset of the same apple data is referred to by description, and its preprocessed file by name only; the apple data card is referred to at `docs/`; an internal tool name is replaced by “引用核验” (citation check); the acquisition is described, as on the data card, as one purchase from one wholesale market. |
| `A12opscan_v18.xlsx` | In one cell, an internal name for the reviewing panel is replaced by “评审” (review). |
| `A13checkpoint_f1_v18.xlsx` | The 58 checkpoint and model-card paths in table a read `checkpoints/`, the directory the script writes to here. |
| `A14reprocheck_f1_v18.xlsx` | An internal round label and internal directory names are replaced by plain descriptions and this folder's `outputs/`; a pointer to an internal report is dropped. |

Process-level intermediates (e.g. the $B=2000$ bootstrap resamples) are not shipped; they
are replayable from the scripts and the fixed seeds.

---

## Reproducing

```bash
git clone https://github.com/2004lryan/papers.git
cd papers/020nir-reference-error-budget
pip install -r requirements.txt
export HSI_DATA_ROOT=/path/to/your/data   # 012_kiwifruit_nir_drymatter/ (+ 003_deephs_fruit_hyperspectral/ for the time-series controls)
python code/A3prep.py                     # kiwifruit csv -> 03data/processed/v18_kiwi_instr.parquet (apple half skipped without the apple data)
python code/97instrbudget_v18.py          # instrument-side error budget
python code/A9semisynth_v18.py            # semi-synthetic degradation (pre-registered V9b)
python code/A10margin_v18.py              # margin rule inversion + lookup
python code/A18maskreplay.py             # kiwifruit missing-channel mask recomputed in the 30 outer training splits
python code/A17designtable.py             # design table and single-face SD from the stored variance components
python code/B0figures_v18.py              # all figures
python code/B1graphabs.py                 # graphical abstract (HTML with inline SVG -> PDF via headless Chrome)
```

The time-series controls start from `code/98deephstraj_v18.py`, which writes
`03data/processed/v18_deephs_traj.parquet` from the DeepHS-Fruit release; the Formal
day-level runs and the controls with non-derived targets (Supplementary S4) sit inside
`A6formal` and `A4formal`, which also need the apple data.

Scripts that need the apple data (`93sscceiling`, `94localsense`, `95splitleak`,
`96satdiag`, `A1consolidate`, `A2forensicfix`, `A4formal`, `A6formal`, `A8meta`,
`A11derived`, `A13checkpoint`, `A15maskcheck`, the apple half of `A3prep`, and table d of
`A17designtable`) will not run, or not in full, without it; their **outputs are
included** in `outputs/` so the downstream analyses and every number in the paper, except
those of the cross-architecture replay, remain checkable.

**Reproducibility.** All models are PLS and closed-form moment estimators — no tensor
operations, CPU only (`torch` is in `requirements.txt` only because `code/export_utils.py`
imports it at module level; the CPU build is enough). Given the seed, a rerun on the same
architecture and BLAS implementation returns the reported values bit for bit; across
architectures the selected component count can move (Supplementary S2.6). Everything split-dependent is run over
five seeds fixed in advance: `[20060515, 20041210, 19810915, 2023, 2024]`. Confidence
intervals use a two-level cluster bootstrap with **seeds as clusters** (an i.i.d. bootstrap
over the 100 repeated splits underestimates the width, because the 20 repeats under one seed
share a random stream).

---

## Layout

```
code/       28 scripts + export_utils.py
outputs/    24 result workbooks (.xlsx) + 5 files of raw per-run records (.json)
figures/    the 7 figures of the manuscript (vector PDF) and the graphical abstract's HTML source
docs/       pre-registered statistical protocol, claim–evidence map, dataset datasheets
CITATION.cff  citation metadata
```

A figure file carries the name the script writes it under, which is not the number it
carries in the manuscript — one main figure moved into the Supplementary Material
during revision:

| In the manuscript | File in `figures/` |
|---|---|
| Figure 1 | `B0figures_v18-fig-a.pdf` |
| Figure 2 | `B0figures_v18-fig-b.pdf` |
| Figure 3 | `B0figures_v18-fig-c.pdf` |
| Figure 4 | `B0figures_v18-fig-e.pdf` |
| Figure S1 | `B0suppfig_v18-fig-a.pdf` |
| Figure S2 | `B0figures_v18-fig-d.pdf` |
| Graphical abstract | `B1graphabs.pdf` |

`code/91instrprobe_v18.py` and `code/92xferpilot_v18.py` are idea-stage pre-checks on two
other public NIR datasets (corn on three instruments; the 2002 pharmaceutical-tablet
shootout); no number from them enters the paper and their outputs are not included.

`code/A3prep.py` is the whole preprocessing step: `prep_apple` writes the apple parquet the
apple data card describes and runs only when the unpublished raw apple tables are present;
`prep_kiwi` writes the kiwifruit parquet from the public data.

`outputs/A13checkpoint_f1_v18.xlsx` and `outputs/A14reprocheck_f1_v18.xlsx` belong to the
reproducibility check of Supplementary S2.6. The first, which keeps the file name it was
written under, comes from `code/A13checkpoint.py`: it refits every model configuration behind
a reported number on the full data, writes the model checkpoints (not shipped) with their model
cards, and lists the selected component counts. The section, figure and table numbers inside
its strings (the `支撑论文位置` column) and in the `论文位置` column of the second workbook are
those of the manuscript when the two were written; `docs/claim_evidence_map.md` gives the
current ones. The script that wrote the second workbook is the one analysis script not in
`code/`: it read the intermediate workbooks of the complete rerun on a second architecture,
which were not retained, so it cannot be rerun; the workbook itself is the record of that
comparison.

Run logs and model checkpoints are runtime products: the scripts create `logs/` and
`checkpoints/` on first run, and neither is shipped here.

### Notes on `docs/`

- `0NSTATISTICAL_PROTOCOL.md` — the analysis plan, cleaning rules and every pass criterion,
  **written down and archived before the final results were seen**. Appendix G records a
  pre-registration whose premise turned out to be wrong (V9) and is **kept rather than
  deleted**, its plan and thresholds unchanged; Appendix H is its corrected successor (V9b) with
  no threshold changed. Wording edits made to the file when it was released are logged in its §7.
- `claim_evidence_map.md` — the claim-by-claim map: each claim bound to the script and
  workbook table it comes from (for the cross-architecture replay, the table that records
  each replayed value; the replay's intermediate products were not retained).

---

## Citing

Please cite the manuscript; `CITATION.cff` carries its metadata. This folder,
<https://github.com/2004lryan/papers/tree/main/020nir-reference-error-budget>, is the
manuscript's reproducibility material.

## License

Code: MIT (see `LICENSE`). The result workbooks and figures are released under
CC BY 4.0. The raw datasets are **not** covered by either — see *Data availability* above.
