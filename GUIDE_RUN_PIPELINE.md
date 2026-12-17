# Guide d'utilisation — `run_pipeline.py`

`run_pipeline.py` est l'assistant en ligne de commande (CLI) permettant de vérifier les prérequis locaux, simuler puis exécuter de manière guidée la génération des datasets de pochettes d'albums (Metal Archives, Discogs, hybride) et leurs graphiques de distribution.

---

## 1. Caractéristiques clés

- **Aucune dépendance externe requise au lancement :** écrit uniquement avec la bibliothèque standard Python (fonctionne avant même d'installer `requirements.txt` pour diagnostiquer ou simuler).
- **Portable :** utilise `sys.executable` et `Path(__file__).resolve().parent`, compatible Linux / Windows et environnements virtuels (`.venv`), quel que soit le dossier courant.
- **Sûr par défaut :**
  - ne lance **jamais** les scrapers réseau (Metal Archives ou Discogs) ;
  - ne lance **jamais** d'entraînement ni d'évaluation ML sans confirmation explicite séparée ;
  - en mode interactif, simule (`dry-run`) tant que l'utilisateur ne tape pas `lancer`.

> **Note commande Python :** utilisez `python3` sur Linux/macOS (ou le Python de votre `.venv` activé). Sous Windows, utilisez `python` ou `py -3`.

---

## 2. Prérequis manuels dans `data/`

Avant de lancer un mode, placez manuellement les fichiers bruts (récupérés sur Nuage ou générés séparément) dans le dossier `data/` à la racine du dépôt :

| Fichier / dossier        | Rôle                                                                | Requis pour               |
| ------------------------ | ------------------------------------------------------------------- | ------------------------- |
| `data/covers/`           | Dossier contenant les pochettes `.jpg` (au moins 1 fichier détecté) | `ma`, `discogs`, `hybrid` |
| `data/bands_genres.json` | Genres bruts par groupe (Metal Archives)                            | `ma`, `hybrid`            |
| `data/discogs_raw.json`  | Réponses brutes de l'API Discogs                                    | `discogs`, `hybrid`       |

Si `data/discogs_raw.json` est absent et que vous souhaitez le recréer depuis l'API Discogs (étape réseau séparée, **jamais** lancée par `run_pipeline.py`) :

1. Copiez `.env.example` vers `.env` et renseignez `DISCOGS_TOKEN`.
2. Lancez séparément :
   ```bash
   python3 data_collection/discogs_scraper.py --cache data/discogs_raw.json
   ```

Les sous-scripts exécutés par `run_pipeline.py` nécessitent les paquets de `requirements.txt` :

```bash
python3 -m pip install -r requirements.txt
```

Pour les étapes ML optionnelles (`--ml`), `torch`, `torchvision` et `transformers` doivent être installés séparément (absents de `requirements.txt`). `iterstrat.ml_stratifiers` (`iterative-stratification`) est optionnel : `src/dataset.py` bascule sur un fallback s'il est absent.

---

## 3. Modes disponibles et scripts enchaînés

| Mode      | Étapes data/stats exécutées                                                                                                                                                                                                    | Sorties générées                                                                  |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------- |
| `ma`      | `scripts/clean_genres.py` → `data_collection/dataset_ml.py` → `scripts/genres_distribution.py` (sauf `--skip-plots`)                                                                                                           | `data/bands_genres_cleaned.json`, `data/dataset_ml.json`, `outputs/genres/*.png`  |
| `discogs` | `data_collection/discogs_dataset.py` → `scripts/genres_distribution.py` (sauf `--skip-plots`)                                                                                                                                  | `data/dataset_discogs_cleaned.json`, `outputs/discogs/*.png`                      |
| `hybrid`  | `clean_genres.py` → `dataset_ml.py` → `discogs_dataset.py` → `data_collection/hybrid_dataset.py` → `scripts/compare_discogs_ma.py` (sauf `--skip-compare`) → `genres_distribution.py` sur les 3 datasets (sauf `--skip-plots`) | Toutes les sorties ci-dessus + `data/dataset_hybrid.json`, `outputs/hybrid/*.png` |

Les 3 graphiques générés dans chaque sous-dossier `outputs/<dossier>/` sont :

- `genres_distribution.png`
- `genres_per_cover.png`
- `genres_cooccurrence_pct.png`

Après chaque génération réussie de `dataset_ml.json`, `dataset_discogs_cleaned.json` ou `dataset_hybrid.json`, `run_pipeline.py` lit le fichier généré et affiche un résumé rapide : **nombre d'entrées**, **nombre de genres distincts** et **nombre de `cover_path` absents du disque**.

> **Attention Git :** `data/dataset_hybrid.json` est actuellement suivi dans Git. Le régénérer en mode `hybrid` modifiera son état dans `git status`.

---

## 4. Utilisation rapide

### A. Mode interactif guidé (recommandé pour une première exécution)

```bash
python3 run_pipeline.py
```

Le script déroule alors 6 étapes :

1. Affiche le diagnostic complet des entrées, des sorties déjà présentes, des dépendances ML (détection légère via `importlib.util.find_spec`, sans import lourd) et des checkpoints `*.pth` présents dans `results/`.
2. Indique quels modes (`ma`, `discogs`, `hybrid`) sont prêts et demande votre choix (`q` pour quitter).
3. Demande si vous voulez générer les graphiques (`[O/n]`) et, en mode `hybrid`, lancer la comparaison Discogs / Metal Archives (`[O/n]`).
4. Demande de taper **`lancer`** (ou `l`) pour exécuter réellement ; **toute autre réponse lance une simulation (`dry-run`)**.
5. Liste les fichiers qui seront créés ou écrasés et demande une confirmation explicite (`[o/N]`) si des sorties existent déjà. Refuser annule proprement (code `0`) sans proposer d'étape ML.
6. Propose enfin une étape ML optionnelle (défaut : `none`).

### B. Simulation sans risque (`--dry-run`)

Affiche le diagnostic, les fichiers qui seraient écrasés et la liste exacte des commandes prévues, sans rien exécuter ni demander de saisie :

```bash
python3 run_pipeline.py --mode hybrid --dry-run
python3 run_pipeline.py --mode ma --dry-run --skip-plots
python3 run_pipeline.py --mode hybrid --dry-run --ml evaluate
```

### C. Exécution directe en ligne de commande

```bash
# Générer le dataset Metal Archives et ses graphiques (sans confirmer si aucun fichier existant)
python3 run_pipeline.py --mode ma

# Générer uniquement le dataset hybride (sans graphiques ni comparaison), en confirmant les écrasements
python3 run_pipeline.py --mode hybrid --skip-plots --skip-compare --yes

# Générer uniquement le dataset Discogs nettoyé et ses graphiques
python3 run_pipeline.py --mode discogs --yes
```

---

## 5. Référence des options CLI

| Option           | Valeurs                                                                                                                  | Effet                                                                                                          |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| `-h`, `--help`   | —                                                                                                                        | Affiche l'aide et quitte.                                                                                      |
| `--mode`         | `ma`, `discogs`, `hybrid`                                                                                                | Sélectionne la pipeline data. Obligatoire en exécution non interactive (code `2` sinon).                       |
| `--dry-run`      | flag                                                                                                                     | Simulation : diagnostic + commandes prévues, sans exécution ni saisie.                                         |
| `--skip-plots`   | flag                                                                                                                     | Ignore les appels à `scripts/genres_distribution.py`.                                                          |
| `--skip-compare` | flag                                                                                                                     | Ignore `scripts/compare_discogs_ma.py` (mode `hybrid`).                                                        |
| `--yes`          | flag                                                                                                                     | Confirme automatiquement l'écrasement des sorties **data/stats uniquement** (ne valide jamais le ML).          |
| `--ml`           | `none` (défaut), `evaluate`, `train-convnext`, `train-dinov2`, `train-dinov2-phaseb`, `train-dinov2-4blocks`, `ensemble` | Étape ML optionnelle à exécuter après les données.                                                             |
| `--yes-ml`       | flag                                                                                                                     | Confirmation **séparée**, obligatoire en mode non interactif pour exécuter réellement `evaluate` ou `train-*`. |

---

## 6. Étape ML optionnelle (`--ml`)

| Valeur `--ml`          | Script appelé                 | Comportement / prérequis                                                                                                                                                                                   |
| ---------------------- | ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `none`                 | —                             | Aucune étape ML (défaut).                                                                                                                                                                                  |
| `evaluate`             | `src/evaluate.py`             | Nécessite `results/best_model.pth`. Utilise **`convnext-base`** par défaut sans option CLI pour changer d'architecture (ne convient pas directement à un checkpoint DINOv2).                               |
| `train-convnext`       | `src/train.py`                | Crée `results/` automatiquement avant lancement.                                                                                                                                                           |
| `train-dinov2`         | `src/train_dinov2.py`         | Crée `results/` automatiquement.                                                                                                                                                                           |
| `train-dinov2-phaseb`  | `src/train_dinov2_phaseb.py`  | Crée `results/` automatiquement.                                                                                                                                                                           |
| `train-dinov2-4blocks` | `src/train_dinov2_4blocks.py` | Crée `results/` automatiquement.                                                                                                                                                                           |
| `ensemble`             | `src/ensemble_dinov2.py`      | **Indicatif uniquement (jamais exécuté)** : affiche la commande et les dossiers attendus sous `archives/2026_12_14_results_dinov2_phaseb_hybrid/` et `archives/2026_12_14_results_dinov2_4blocks_hybrid/`. |

Points de vigilance importants :

- Les scripts ML listés lisent **`data/dataset_hybrid.json`** par défaut. Si vous lancez `--ml` avec `--mode ma` ou `--mode discogs`, `run_pipeline.py` affiche un avertissement explicite.
- Les entraînements peuvent prendre plusieurs dizaines de minutes (GPU/CUDA fortement recommandé ; repli CPU possible selon le script).
- En non interactif, `--yes` et `--yes-ml` sont deux confirmations distinctes : `--yes` ne lance jamais le ML à lui seul.

Exemple de simulation complète avec ML :

```bash
python3 run_pipeline.py --mode hybrid --dry-run --ml evaluate
```

Exemple d'entraînement non interactif (sur machine GPU avec dépendances ML installées) :

```bash
python3 run_pipeline.py --mode hybrid --yes --ml train-dinov2-4blocks --yes-ml
```

---

## 7. Codes de retour

| Code  | Signification                                                                                                                                                                                                              |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0`   | Succès, simulation (`--dry-run`), annulation interactive volontaire, ou `--ml ensemble` (indicatif).                                                                                                                       |
| `1`   | Prérequis manquant, refus non interactif faute de `--yes` ou `--yes-ml`, erreur de lecture du résumé JSON, dépendances ML ou `results/best_model.pth` absents, ou erreur d'un sous-script (ou son code de sortie positif). |
| `2`   | Lancement non interactif sans `--mode`.                                                                                                                                                                                    |
| `130` | Interruption clavier (`Ctrl+C`).                                                                                                                                                                                           |

---

## 8. Dépannage rapide

- **`[MANQUANT] data/bands_genres.json` ou `data/covers/`** : vérifiez que les fichiers sont placés directement dans `<racine_du_dépôt>/data/` (et que `data/covers/` contient bien des `.jpg`).
- **`[MANQUANT] data/discogs_raw.json`** : requis uniquement pour `discogs` et `hybrid`. Récupérez-le depuis Nuage ou lancez le scraper Discogs séparément.
- **`[BLOQUANT POUR L'EXÉCUTION ML] Dépendance(s) absente(s)`** : installez `torch`, `torchvision` et `transformers` dans votre environnement virtuel (versions compatibles avec votre Python et votre driver CUDA).
- **`[ARRÊT] Relancez avec --yes`** : des sorties existent déjà dans `data/` ou `outputs/` ; passez en interactif ou ajoutez `--yes` pour autoriser leur écrasement.
- **`[ARRÊT] --yes-ml est requis`** : en mode non interactif, ajoutez `--yes-ml` en plus de `--yes` si vous voulez réellement lancer `evaluate` ou `train-*`.
