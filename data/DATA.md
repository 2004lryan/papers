# Datasets — sources, licenses, and availability

This repository ships **data cards** (`../docs/`) and **result tables** (`../04outputs/`), not spectra.
Obtain each dataset from its original repository below.

## The 15 public datasets of the manuscript

| Dataset | Record | License | SHA-256 (first 10) |
|---|---|---|---|
| Wheat grain | [doi:10.5281/zenodo.15838136](https://doi.org/10.5281/zenodo.15838136) | CC BY 4.0 | `aa90b0df79` |
| Wheat grain | [doi:10.5281/zenodo.15838272](https://doi.org/10.5281/zenodo.15838272) | CC BY 4.0 | `8948c63b1c` |
| Wheat grain | [doi:10.5281/zenodo.16108496](https://doi.org/10.5281/zenodo.16108496) | CC BY 4.0 | `707363474c` |
| Wheat grain | [doi:10.5281/zenodo.16759587](https://doi.org/10.5281/zenodo.16759587) | CC BY 4.0 | `c8a09b704a` |
| Handheld soil | [doi:10.5281/zenodo.13122321](https://doi.org/10.5281/zenodo.13122321) | CC BY 4.0 | `548c0a3e27` |
| MIR soil | [doi:10.5281/zenodo.7599269](https://doi.org/10.5281/zenodo.7599269) (OSSL version 1.2) | CC BY or ODbL | `2044946ad5` |
| Swiss soil | [doi:10.5281/zenodo.11204174](https://doi.org/10.5281/zenodo.11204174) | CC BY-NC-SA 4.0 | `c62f64fcc8`, `4cfcb9cf4a`, `bff7dac40d` |
| Austrian soil | [doi:10.5281/zenodo.15772618](https://doi.org/10.5281/zenodo.15772618) | CC BY 4.0 | `481fbd73c7` |
| Brazilian soil | [doi:10.5281/zenodo.8361419](https://doi.org/10.5281/zenodo.8361419) | CC BY 4.0 | `bbdb92f3d3` |
| Chicken breast | [doi:10.17632/cp2hdhkys3](https://doi.org/10.17632/cp2hdhkys3) | CC BY 4.0 | `be985cb358` |
| Broiler parts | [doi:10.17632/7hv3yzbdwy](https://doi.org/10.17632/7hv3yzbdwy) | CC BY 4.0 | `1d4b9422d9` |
| Beef patties | [doi:10.5281/zenodo.21639596](https://doi.org/10.5281/zenodo.21639596) | CC BY-NC | `22faadd6bd`, `9ecf0c3a92` |
| Milk | [doi:10.6084/m9.figshare.23716995](https://doi.org/10.6084/m9.figshare.23716995) | CC BY 4.0 | `d190dc8ef5` |
| Wheat toxin | [doi:10.5281/zenodo.20931696](https://doi.org/10.5281/zenodo.20931696) | CC BY 4.0 | `a3257b1a8b`, `12107cbc35` |
| Cassava | [doi:10.6084/m9.figshare.30518312](https://doi.org/10.6084/m9.figshare.30518312) | CC BY 4.0 | `9cde9d1b1c` |
| Pine needles | [doi:10.5281/zenodo.17732890](https://doi.org/10.5281/zenodo.17732890) | CC BY 4.0 | `6af0499b52` |
| Gasoline | [Hugging Face, FuelRamanSpectraBenchtop](https://huggingface.co/datasets/chlange/FuelRamanSpectraBenchtop) | CC BY 4.0 | `1826a0f084`, `7dddccb0f0`, `a16a4971ed` |
| Gasoline | [Hugging Face, FuelRamanSpectraHandheld](https://huggingface.co/datasets/HTW-KI-Werkstatt/FuelRamanSpectraHandheld) | CC BY 4.0 | `983f6100a6`, `04ea932ccf`, `d99f2a9640` |
| Urine | [doi:10.5281/zenodo.19369604](https://doi.org/10.5281/zenodo.19369604) | CC BY 4.0 | `468ea7058c`, `28272edcf2` |

The licenses of the beef patties and Swiss soil are limited to non-commercial use. The repository page of
the beef patties states CC BY 4.0 and the paper CC BY-NC; the stricter one is followed. The urine files
were taken from a mirror in a public Raman benchmark collection. `code/107_new_dataset_inventory.py`
prepares the spectra and labels from these files; its docstring gives the rules for each dataset.

## Apple spectra of the earlier analysis (not in this repo; available on request)

| Dataset | Modality | Availability | SHA-256 (16) |
|---|---|---|---|
| Apple Vis-NIR (3 acquisition years, 4 declared origins in 9 year-by-origin groups; 1,950 fruits, 4,529 spectra) | 2018 and 2019: fibre-optic transmission spectra; 2025: hyperspectral reflectance imaging; harmonised to 229 bands (591–1001 nm) | Acquired by the authors. Available from the corresponding author (huanghua@xjau.edu.cn) on request. | `f5c0afff9b18c3eb` |

Data cards for the apple benchmark are in `../docs/`.

## Five public datasets of the earlier analysis (download from the official source)

| Dataset | Modality / drift axis | Source | SHA-256 (16) |
|---|---|---|---|
| OliveOil (memorisation ceiling only — split by index, not by domain; excluded from the analysis) | FT-IR, 4 countries | [UCR Time Series Archive](https://www.timeseriesclassification.com/description.php?Dataset=OliveOil) | `472c5b73157b2e0f` |
| Cargill corn | NIR, 3 instruments (m5/mp5/mp6) | [Eigenvector Research](https://eigenvector.com/resources/data-sets/) | `e28fd4be274a54ca` |
| IDRC 2002 tablet ("shootout") | NIR, 2 instruments | [Eigenvector Research](https://eigenvector.com/resources/data-sets/) | `129a32ec9e194e56` |
| Anderson mango | NIR, 4 harvest seasons | [Mendeley Data](https://data.mendeley.com/datasets/46htwnp833) | `86159e2df9244fa5` |
| Wohlers kiwifruit, unit KK1 | NIR, 2017, 2018 and 2019 harvest seasons on one instrument; the analysis keeps the spectra of unit KK1 | [figshare](https://doi.org/10.6084/m9.figshare.21747983) | `37157f2c42a5d441` |
| Indian Pines | AVIRIS hyperspectral, spatial split | [EHU / Purdue](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) | cube `ec2f8808710919d5` / gt `65c4687a8ab04f6d` |

Each dataset is used under its own license; please cite the original sources.
`code/fetch_datasets.py --list` prints the pointers of these five datasets.
