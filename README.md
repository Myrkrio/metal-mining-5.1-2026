# PAO Metal Mining

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python runtime observed: 3.14](<https://img.shields.io/badge/Python-3.14%20(observed)-yellow>)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?logo=pandas&logoColor=white)](https://pandas.pydata.org/)

Large-scale analysis of heavy metal music through Natural Language Processing (NLP) on song lyrics and Computer Vision / multi-label classification on album covers.

**Note:** "PAO" is a French acronym for "Projet d'Approfondissement et d'Ouverture" (Deepening and Opening Project), a school project at [INSA Rouen Normandie](https://www.insa-rouen.fr/en).

> The Python 3.14 badge reports the runtime observed in the local audit environment only. Full ML dependency compatibility with Python 3.14 has not been verified.

## Objective

- **NLP & Lyrics Analysis (initial project):** Examine vocabulary, themes, emotions, and stylistic evolution of metal music through a large corpus of lyrics.
- **Album Cover Classification (2026 extension):** Prepare album-cover datasets with multi-label genre annotations and train computer-vision models to predict musical genres from cover artwork.

## Project Structure

### `data_collection/`

- **`scraper.py`**: Distributed scraping of lyrics via DarkLyrics (quarter system for parallel work).
- **`metallum_webscraper.py`**: Scraping of musical genres via Metal Archives (Selenium).
- **`scrap_band.py`**: Metal Archives band/genre scraping utility.
- **`scrap_cover.py`** and **`enrich_covers.py`**: Cover retrieval and enrichment helpers. These scripts may use a browser or network; they are not part of the offline dataset-generation steps below.
- **`merge_progress_files.py`**: Merging of lyrics progress files and automatic language detection.
- **`recalculate_languages.py`**: Language detection recalculation utility.
- **`dataset_ml.py`**: Matches local covers with cleaned Metal Archives genres and writes `data/dataset_ml.json`.
- **`discogs_scraper.py`**: Retrieves album metadata from Discogs; reads `DISCOGS_TOKEN` from `.env` and uses the network.
- **`discogs_dataset.py`**: Builds the Discogs-labelled cover dataset from `data/discogs_raw.json`.
- **`hybrid_dataset.py`**: Gives Discogs labels priority per album and falls back to Metal Archives labels.

### `data_loading/`

- **`dataset_loader.py`**: Loading and parsing of the historical lyrics dataset.
- **`filters.py`**: Data filtering functions (language, genre, etc.).
- **`covers_loader.py`**: Locates available cover images for historical analysis.

### `metrics/`

- **`song_metrics.py`**: Main function for computing song-level metrics.
- **`swear_words.py`**: Swear word ratio calculation.
- **`readability.py`**: Coleman–Liau Readability Index computation.
- **`metalness.py`**: Metalness metric (word specificity to Metal vs Non-Metal corpus).
- **`metallitude.py`**: Metallitude metric (cross TF-IDF).
- **`sentiment.py`**: Sentiment analysis using VADER.

### `clustering/`

- **`artists_tf_idf.py`** and **`albums_tf_idf.py`**: TF-IDF vectorization for artists and albums.
- **`clustering_MRSW.py`**: Clustering based on Metalness, Readability, and Swear words.
- **`albums_clustering.py`**: Album-level clustering analysis.
- **`cluster_labeling.py`**: Automatic cluster labeling and interpretation.

### `visualization/`

- **`metrics_plots.py`**: General metric visualization functions.
- **`sentiment_plots.py`**: Sentiment analysis visualizations.
- **`wordcloud.py`**: Word cloud generation.
- **`distribution.py`**: Historical lyrics distributions and 2026 genre distribution/co-occurrence plots.

### `aggregation/`

- **`aggregation.py`**: Aggregation functions (by artist, by year, etc.).

### `scripts/`

- **`metrics_analysis.py`**: Swear words, readability, and "stupidity curve" analysis.
- **`sentiment_analysis.py`**: Sentiment analysis and emotional valence.
- **`metalness_computation.py`** and **`metallitude_computation.py`**: NLP metric computation.
- **`dataset_distribution.py`** and **`covers_distribution.py`**: Historical dataset and cover distribution analyses.
- **`top_romanian_artists.py`**: Analysis of Romanian metal artists.
- **`clean_genres.py`**: Metal Archives genre normalization.
- **`compare_discogs_ma.py`**: Comparison of Discogs and Metal Archives coverage and labels.
- **`genres_distribution.py`**: Genre distribution and co-occurrence statistics and plots.

### `utils/`

- **`metalness_loader.py`**: Loading precomputed Metalness data.
- **`covers_processing.py`**: Cover distribution helpers.
- **`extract_top_bands.py`**: Extracts bands for the Metal Archives scraper.
- **`genres_processing.py`**: Genre normalization, statistics, and co-occurrence-based rare-genre merging.

### `resources/`

- **`stopwords_eng.txt`**: English stopword list used for NLP text filtering.
- **`swear_words_eng.txt`**: English profanity vocabulary used to calculate swear-word ratios.
- **`vader_lexicon.txt`**: VADER sentiment lexicon used for sentiment analysis.

### `src/` — Multi-label image classification

The 2026 ML code includes ConvNeXt, DINOv2, and ResNet model options. Key modules are `dataset.py`, `models.py`, `train.py`, `train_dinov2.py`, `train_dinov2_4blocks.py`, `train_dinov2_phaseb.py`, `evaluate.py`, `ensemble_dinov2.py`, `asymmetric_loss_multi.py`, `tsne_embeddings.py`, `umap_embeddings.py`, and `matrice.py`. Training/evaluation scripts operate on local datasets and checkpoints; consult [CAHIER_DE_RECHERCHE.md](CAHIER_DE_RECHERCHE.md) for experiment protocols and metrics. `dataset.py`, `train.py`, the three `train_dinov2*.py` scripts, `evaluate.py`, and `ensemble_dinov2.py` default to `data/dataset_hybrid.json`; `umap_embeddings.py`, `tsne_embeddings.py`, and `matrice.py` default to `data/dataset_ml.json`. `evaluate.py`, `umap_embeddings.py`, `tsne_embeddings.py`, and `matrice.py` use `./results/best_model.pth` and ConvNeXt-base by default (fixed in the latter two); evaluating DINOv2 with `evaluate.py` requires a matching checkpoint path and explicit `architecture`.

## Current Data Snapshot (2026)

The counts below describe the local files inspected for this README update. They can differ from archived experiment snapshots.

| File                                | Current observed contents                                                                                                   |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `data/bands_genres.json`            | 8,860 raw band entries.                                                                                                     |
| `data/bands_genres_cleaned.json`    | 6,699 bands and 28 distinct normalized genres.                                                                              |
| `data/dataset_ml.json`              | 14,254 covers and 23 genres; rare genres merged/removed by `merge_rare_genres` with `min_samples=45` and `min_ratio=0.004`. |
| `data/dataset_discogs_cleaned.json` | 12,913 covers and 20 genres.                                                                                                |
| `data/dataset_hybrid.json`          | 14,311 covers and 20 genres: Discogs priority for 12,913 entries and Metal Archives fallback for 1,398 entries.             |

**Archived experiment snapshots:** `CAHIER_DE_RECHERCHE.md` records slightly different snapshots or local cover availability: enriched `dataset_ml` at 14,217 covers/25 genres for EXP-CV-14→17; `dataset_discogs_cleaned` at 13,033/20 for EXP-CV-18→21; and `dataset_hybrid` at 14,311 entries/20 genres, with 14,139 covers present and 172 Metal Archives entries without a cover, for EXP-CV-22→25 (see `CAHIER_DE_RECHERCHE.md`, summary and experiment log). These are historical experiment figures, not the current local-file counts above.

## Data and Output Files

### Tracked in standard Git

- Project code, documentation, resources, and `outputs/` figures.
- `outputs/1.png` through `outputs/46.png` are the historical figures referenced by `REPORT.md`.
- `outputs/genres/`, `outputs/discogs/`, and `outputs/hybrid/` contain three distribution/co-occurrence plots per dataset.
- **`data/dataset_hybrid.json` is currently tracked as a regular JSON file in this repository.** Whether it should remain tracked in Git or move to local-only/Nuage storage is to be confirmed by the team.

### Tracked with Git LFS

The following tracked paths are LFS pointers in the inspected checkout. Install/configure `git-lfs` and retrieve the real payloads before using them:

- `data/dataset.json`
- `data/artists_list.json`
- `cache/hedonometer.csv`
- `cache/non_metal_lyrics.csv`

### Local only / ignored by Git

- `data/covers/`
- `data/bands_genres.json`
- `data/bands_genres_cleaned.json`
- `data/dataset_ml.json`
- `data/discogs_raw.json`
- `data/dataset_discogs_cleaned.json`
- `results/`, `archives/`, and `.env`

The current checkout does not contain `results/` or `archives/`. Keep local tokens, datasets, and model weights out of standard Git unless the team explicitly decides otherwise.

### Offline / External Storage (Nuage)

**Storage location:** [Nuage link](https://nuage.insa-rouen.fr/index.php/apps/files/files/37142003?dir=/2026-PAO-Metal-Mining)

Host the local-only datasets and cover images listed above, archived model weights/checkpoints, and (if needed) backups of large Git LFS payloads.

## Installation

Install the dependencies listed for the data/NLP workflows:

```bash
python3 -m pip install -r requirements.txt
```

`requirements.txt` does **not** contain the ML dependencies `torch`, `torchvision`, or `transformers`. `iterative-stratification` is optional in `src/dataset.py` (a fallback split is used if it is unavailable); `plotly` is optional for interactive 3D UMAP output. Choose compatible versions for the target Python/CUDA environment before installing them. The audited local runtime is Python 3.14 (`python3` / `.venv`); complete ML compatibility with Python 3.14 has not been verified.

Before starting an ML training script, create its checkpoint output directory:

```bash
mkdir -p results
```

## Usage

Run data commands from the repository root. The builders use local files; the Discogs scraper is a separate network step.

### Discogs scraping prerequisite

`data_collection/discogs_dataset.py` requires `data/covers/` and `data/discogs_raw.json`. If the raw Discogs file is not available locally, create `.env` from `.env.example`, set `DISCOGS_TOKEN`, then run this scraper separately. It checks the Discogs API and makes network requests:

```bash
python3 data_collection/discogs_scraper.py --cache data/discogs_raw.json
```

Do not run the scraper when working offline or without the required authorization.

### Guided CLI runner

Run `python3 run_pipeline.py` for an interactive local-data workflow, or preview a mode without executing commands with `python3 run_pipeline.py --mode hybrid --dry-run`. Use `--mode ma|discogs|hybrid` for direct selection, `--skip-plots` to omit plots, and `--skip-compare` to omit the hybrid comparison. The optional `--ml` stage defaults to `none` and requires separate confirmation for real evaluation or training. The runner never launches network scrapers and reports missing local inputs.

For prerequisites, CLI flags, ML warnings, and exit codes, see the detailed French usage guide in **[GUIDE_RUN_PIPELINE.md](GUIDE_RUN_PIPELINE.md)** (also mirrored on Nuage).

### Dataset generation and analysis order

Required local inputs include `data/covers/`, `data/bands_genres.json`, and `data/discogs_raw.json` (the last may be produced by the separate scraper step above).

```bash
# 1. Normalize raw Metal Archives genres
python3 scripts/clean_genres.py

# 2. Match covers and merge rare genres
python3 data_collection/dataset_ml.py

# 3. Build the cleaned Discogs-labelled dataset
python3 data_collection/discogs_dataset.py

# 4. Build the hybrid dataset (Discogs priority, Metal Archives fallback)
python3 data_collection/hybrid_dataset.py

# 5. Compare Discogs and Metal Archives datasets
python3 scripts/compare_discogs_ma.py

# 6. Generate plots for each dataset (input and output are selectable)
python3 scripts/genres_distribution.py -i data/dataset_ml.json -o outputs/genres
python3 scripts/genres_distribution.py -i data/dataset_discogs_cleaned.json -o outputs/discogs
python3 scripts/genres_distribution.py -i data/dataset_hybrid.json -o outputs/hybrid
```

The hybrid generator gives Discogs precedence for a cover and uses Metal Archives as fallback. The comparison script reads the three local MA/Discogs JSON datasets. `dataset_ml.py`, `discogs_dataset.py`, `hybrid_dataset.py`, and `compare_discogs_ma.py` do not support CLI configuration and are intended to run from the repository root.

### `--help` behavior

Only `scripts/clean_genres.py` and `scripts/genres_distribution.py` support `--help` without running their processing. `data_collection/dataset_ml.py`, `data_collection/discogs_dataset.py`, `data_collection/hybrid_dataset.py`, `scripts/compare_discogs_ma.py`, and `src/evaluate.py` call their processing entrypoints directly and do not parse command-line arguments; do not use `--help` with them as a safety check.

### NLP lyrics analysis scripts

Run the historical lyrics scripts from the repository root. They require the historical dataset and relevant resources to be available.

```bash
# Metrics analysis (swear words, readability)
python3 scripts/metrics_analysis.py [--json data/dataset.json] [--sample N]

# Sentiment analysis
python3 scripts/sentiment_analysis.py

# Metalness computation
python3 scripts/metalness_computation.py

# Metallitude computation
python3 scripts/metallitude_computation.py
```

## Main Metrics (NLP)

1. **Swear word ratio**: Proportion of profane words.
2. **Coleman–Liau Readability Index**: Text complexity.
3. **Metalness**: Specificity of a word to the Metal corpus vs Non-Metal (log-ratio + sigmoid).
4. **Metallitude**: Cross TF-IDF (TF on Metal, IDF on Non-Metal).

## Key Results (historical NLP project)

- Clear distinction between "extreme" metal (Death/Black) and "melodic" metal (Power/Heavy) via multivariate clustering.
- Inverse correlation between Metallitude and Happiness (emotional valence).
- Temporal evolution of vocabulary and profanity since the 1970s.

## Detailed Documentation

For the initial NLP methodology, results, visualizations, and conclusions, see **[REPORT.md](REPORT.md)**. For the 2026 CV experiment protocols and metrics, see **[CAHIER_DE_RECHERCHE.md](CAHIER_DE_RECHERCHE.md)**.

## Credits

- **Album Cover Classification & Genre Taxonomy (2026):** Nathan Levasseur & Yohann Guénégou
- **Initial NLP & Lyrics Analysis (2025):** Rayen, Mathis, Nizar, and Florent

## Sources

- [When Heavy Metal Meets Data Science](https://blog.lucaballore.com/)
- [GitHub - deep-metal](https://github.com/lballore/deep-metal)
- [The Hedonometer](https://hedonometer.org/words/labMT-en-v2/)
- [Encyclopaedia Metallum](https://www.metal-archives.com/)
- [Discogs API](https://www.discogs.com/developers)
