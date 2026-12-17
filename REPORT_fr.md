# Rapport final — PAO Metal Mining

**Projet :** PAO Metal Mining — INSA Rouen Normandie (ITI5, semestre d'automne 2026) | **Équipe :** Nathan Levasseur & Yohann Guénégou | **Encadrement :** Florian Yger et Pierrick Tranouez | **Date :** 17 décembre 2026 | **Stockage externe (Nuage) :** https://nuage-21.insa-rouen.fr/index.php/apps/files/files/35936067?dir=/PAO-MetalMining

> **Contexte.** La phase initiale d’analyse NLP des paroles (2025) est archivée séparément pour préserver son contenu et ses liens de figures.
> Le présent rapport porte exclusivement sur les travaux de l’automne 2026 consacrés aux pochettes d’albums.
> Voir le [rapport archivé NLP 2025](REPORT_NLP_2025.md).

---

# I. Objectif et cadrage du semestre

Le PAO ITI5 2026 Metal-Mining porte sur la classification multi-label de genres musicaux à partir de pochettes d’albums metal. Le projet comprend deux volets complémentaires : construire des jeux de données dont les labels ont des granularités différentes, puis entraîner et évaluer des modèles de vision par ordinateur. Une pochette peut porter plusieurs genres ; il ne s’agit donc pas de choisir une unique classe parmi des catégories mutuellement exclusives.

Les résultats doivent être lus selon la définition de labels et le split qui les ont produits. En particulier, les labels Metal Archives sont principalement associés au groupe, ceux de Discogs à l’album, et les labels hybrides utilisent Discogs en priorité puis Metal Archives en repli.

## A. Grandes étapes et choix techniques

Le projet s’est d’abord concentré sur la collecte et l’organisation de pochettes, avec un travail de normalisation et de réduction de la taxonomie des genres. Le problème a ensuite été formulé comme une classification multi-label et doté d’une tête de classification personnalisée séparée de l’extracteur visuel. La disponibilité des styles Discogs par album a conduit à privilégier la qualité et la granularité des labels plutôt que la seule complexification du modèle. Enfin, les expériences ont comparé une perte asymétrique, plusieurs profondeurs de fine-tuning de DINOv2 et des ensembles de modèles, tandis que le pipeline de données, les métriques et les artefacts étaient structurés pour faciliter leur reproduction et leur passation.

# II. Données, labels et préparation

## A. Sources et granularité des labels

- **Metal Archives (MA)** fournit des genres au niveau du groupe. Dans `dataset_ml.json`, la même liste de genres de groupe est associée aux pochettes de ses albums ; cela ne garantit pas que chaque album porte effectivement tous ces genres.
- **Discogs** fournit des styles au niveau de la fiche album. Le code `data_collection/discogs_dataset.py` nettoie ces styles, les réduit à une taxonomie commune, puis construit `dataset_discogs_cleaned.json` à partir des pochettes locales appariées.
- **Hybride** : `data_collection/hybrid_dataset.py` joint les jeux par nom de fichier de pochette ; une entrée Discogs prime, et MA sert de repli quand l’entrée Discogs correspondante manque.

L’analyse des fichiers de données disponibles au 17 décembre 2026 donne les effectifs suivants. Les snapshots employés lors des entraînements sont présentés séparément en III.C, car ils ne correspondent pas tous aux jeux actuels.

| Ressource locale                    |                                                  Effectif ou contenu observé |
| ----------------------------------- | ---------------------------------------------------------------------------: |
| `data/covers/`                      |                                                       14 404 fichiers `.jpg` |
| `data/bands_genres.json`            |                                                         8 860 entrées brutes |
| `data/bands_genres_cleaned.json`    |                                          6 699 groupes, 28 genres normalisés |
| `data/discogs_raw.json`             | 14 363 clés, 13 792 valeurs non nulles, 13 713 entrées comportant des styles |
| `data/dataset_ml.json`              |                                                  14 254 pochettes, 23 genres |
| `data/dataset_discogs_cleaned.json` |                                                  12 913 pochettes, 20 genres |
| `data/dataset_hybrid.json`          |        14 311 entrées, 20 genres : 12 913 sources Discogs et 1 398 replis MA |

**Suivi des données.** `data/dataset_hybrid.json` est suivi dans Git comme fichier JSON standard, tandis que `CAHIER_DE_RECHERCHE.md` (état du 14 décembre 2026) le mentionne encore comme non versionné. Ce point est à harmoniser dans le cahier lors de la passation. Les autres fichiers locaux de données cités ici et `data/covers/` sont ignorés par Git selon `.gitignore`.

## B. Normalisation et fusion des genres rares

`utils/genres_processing.py` normalise les styles en racines de genres reconnues. Le code harmonise des synonymes et variantes orthographiques, retire les compléments entre parenthèses et les expressions « with … », et peut propager le suffixe « Metal » dans les styles séparés par une barre oblique. Les tags hors de la liste de racines acceptées ne produisent pas de label.

La fonction `merge_rare_genres` calcule le seuil $T=\max(m,\lfloor rN\rfloor)$, où $N$ est le nombre d’entrées, $m=45$ et $r=0,004$ dans les générateurs MA et Discogs. Une classe est rare si son effectif est **strictement inférieur** à $T$ ; une classe d’effectif égal à $T$ est conservée parmi les classes majeures. Chaque classe rare est remplacée par la ou les classes majeures avec lesquelles elle coapparaît le plus souvent. Les égalités sont donc conservées ; une classe rare sans cooccurrence est supprimée, et une pochette n’est écartée que si elle ne porte plus aucun label.

La reproduction des règles de génération à partir des entrées locales concorde avec les labels des trois JSON finaux. Les correspondances effectivement appliquées sont les suivantes :

| Jeu            | $N$ avant fusion | Seuil $T$ | Correspondances appliquées                                                                                                                             | Pochettes retirées |
| -------------- | ---------------: | --------: | ------------------------------------------------------------------------------------------------------------------------------------------------------ | -----------------: |
| Metal Archives |           14 254 |        57 | `Alternative` → `Progressive` ; `Drone` → `Doom` ; `Goregrind` → `Death` ; `Southern` → `Sludge` ; `War` → `Black` et `Death` (cooccurrence à égalité) |                  0 |
| Discogs        |           12 913 |        51 | `Alternative` → `Groove` ; `Funk` → `Heavy` ; `Goregrind` → `Death` ; `Neo-Classical` → `Progressive` ; `Nu` → `Thrash` ; `Unblack` → `Black`          |                  0 |
| Hybride        |           14 311 |        57 | `Nu` → `Death` ; `Pagan` → `Doom` et `Folk` (cooccurrence à égalité) ; `Stoner` → `Doom`                                                               |                  0 |

Ces mappings reflètent le contenu local actuel. Ils expliquent notamment la disparition de `Nu`, `Pagan` et `Stoner` du jeu hybride après fusion ; ils restent présents dans le jeu MA local, où leurs effectifs atteignent le seuil ou le dépassent.

## C. Effectifs complets des genres dans les JSON locaux

Chaque valeur de genre compte le nombre de pochettes portant cette étiquette. Le pourcentage est calculé sur le nombre total de pochettes du jeu correspondant, et les genres peuvent se chevaucher : les pourcentages ne sont donc pas censés sommer à 100 %.

| Genre                             |   MA n |  MA % | Discogs n | Discogs % | Hybride n | Hybride % |
| --------------------------------- | -----: | ----: | --------: | --------: | --------: | --------: |
| Avant-garde                       |    173 |  1,21 |       233 |      1,80 |       255 |      1,78 |
| Black                             |  3 362 | 23,59 |     3 153 |     24,42 |     3 375 |     23,58 |
| Death                             |  5 073 | 35,59 |     4 207 |     32,58 |     4 550 |     31,79 |
| Deathcore                         |    347 |  2,43 |       198 |      1,53 |       229 |      1,60 |
| Doom                              |  1 635 | 11,47 |     1 335 |     10,34 |     1 528 |     10,68 |
| Folk                              |    338 |  2,37 |       299 |      2,32 |       344 |      2,40 |
| Gothic                            |    984 |  6,90 |       547 |      4,24 |       664 |      4,64 |
| Grindcore                         |    434 |  3,04 |       359 |      2,78 |       376 |      2,63 |
| Groove                            |    659 |  4,62 |       125 |      0,97 |       180 |      1,26 |
| Heavy                             |  1 850 | 12,98 |     2 892 |     22,40 |     3 127 |     21,85 |
| Industrial                        |    103 |  0,72 |        67 |      0,52 |        81 |      0,57 |
| Metalcore                         |    700 |  4,91 |       317 |      2,45 |       436 |      3,05 |
| Nu                                |     81 |  0,57 |         0 |      0,00 |         0 |      0,00 |
| Pagan                             |     60 |  0,42 |         0 |      0,00 |         0 |      0,00 |
| Post                              |    144 |  1,01 |        85 |      0,66 |       108 |      0,75 |
| Power                             |  1 996 | 14,00 |       922 |      7,14 |     1 064 |      7,43 |
| Progressive                       |  1 020 |  7,16 |       829 |      6,42 |       958 |      6,69 |
| Sludge                            |    386 |  2,71 |       146 |      1,13 |       224 |      1,57 |
| Speed                             |    412 |  2,89 |       353 |      2,73 |       369 |      2,58 |
| Stoner                            |    184 |  1,29 |         0 |      0,00 |         0 |      0,00 |
| Symphonic                         |    311 |  2,18 |       557 |      4,31 |       596 |      4,16 |
| Thrash                            |  1 976 | 13,86 |     1 604 |     12,42 |     1 777 |     12,42 |
| Viking                            |    197 |  1,38 |       306 |      2,37 |       311 |      2,17 |
| **Total d’étiquettes distinctes** | **23** |     — |    **20** |         — |    **20** |         — |

La moyenne et le ratio max/min précisent la structure de ces distributions. Le ratio compare l’effectif du genre le plus fréquent à celui du moins fréquent ; il ne s’agit pas du nombre de pochettes portant plusieurs genres.

| Jeu            | Moyenne de genres par pochette | Genre le plus fréquent | Genre le moins fréquent | Ratio max/min |
| -------------- | -----------------------------: | ---------------------- | ----------------------- | ------------: |
| Metal Archives |                          1,573 | Death (5 073)          | Pagan (60)              |        84,55× |
| Discogs        |                          1,435 | Death (4 207)          | Industrial (67)         |        62,79× |
| Hybride        |                          1,436 | Death (4 550)          | Industrial (81)         |        56,17× |

## D. Répartition du nombre de genres par pochette

| Genres par pochette | MA : nombre (%) | Discogs : nombre (%) | Hybride : nombre (%) |
| ------------------: | --------------: | -------------------: | -------------------: |
|                   1 | 7 747 (54,35 %) |      8 208 (63,56 %) |      9 091 (63,52 %) |
|                   2 | 5 050 (35,43 %) |      3 893 (30,15 %) |      4 315 (30,15 %) |
|                   3 |  1 272 (8,92 %) |         723 (5,60 %) |         804 (5,62 %) |
|                   4 |    163 (1,14 %) |          79 (0,61 %) |          91 (0,64 %) |
|                   5 |     22 (0,15 %) |           7 (0,05 %) |           7 (0,05 %) |
|                   6 |      0 (0,00 %) |           2 (0,02 %) |           2 (0,01 %) |
|                   7 |      0 (0,00 %) |           0 (0,00 %) |           0 (0,00 %) |
|                   8 |      0 (0,00 %) |           1 (0,01 %) |           1 (0,01 %) |
| **Total pochettes** |      **14 254** |           **12 913** |           **14 311** |

La distribution par genre diffère sensiblement selon la provenance des labels. La part de `Heavy` passe de 12,98 % dans MA à 22,40 % dans Discogs et 21,85 % dans l’hybride, tandis que `Power` recule de 14,00 % à 7,14 % et 7,43 %, et `Groove` de 4,62 % à 0,97 % et 1,26 %. La part des pochettes mono-label augmente de 54,35 % à environ 63,5 % dans les deux jeux à labels d’album. Cette structure est cohérente avec la granularité des sources : les genres attribués à un groupe peuvent accumuler des genres secondaires à l’échelle de toute sa discographie, alors que les styles par album sont plus ciblés ; certains albums Discogs ne portent toutefois qu’un tag générique `Heavy`. Dans l’hybride, les genres rares provenant du repli MA sont fusionnés par la règle de cooccurrence : `Nu` → `Death`, `Pagan` → `Doom` et `Folk` à égalité, `Stoner` → `Doom`.

## E. Comparaison descriptive Discogs / Metal Archives

La comparaison descriptive réalisée avec `scripts/compare_discogs_ma.py` met en évidence les résultats suivants dans les données locales :

- 13 528 fiches trouvées sur Discogs parmi 14 254 pochettes MA, soit 94,9 % ; 77 fiches trouvées sans style exploitable.
- 12 856 albums communs exploitables (90,2 % des pochettes MA).
- Au moins un genre commun pour 11 446 albums sur 12 856, soit 89,0 % ; égalité stricte des ensembles de genres pour 5 956, soit 46,3 %.
- Similarité de Jaccard moyenne : 0,663, avec, pour deux ensembles de genres $A$ et $B$ :

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

- 1 640 groupes multi-albums ont des labels Discogs qui varient d’un album à l’autre.
- 1 647 albums communs, soit 12,8 %, ont été réduits au seul tag `Heavy` dans Discogs.

Le tableau présente les quinze styles bruts rejetés les plus fréquents par les règles de nettoyage ; les effectifs correspondent aux occurrences de chaque tag :

| Rang | Style brut rejeté | Occurrences |
| ---: | ----------------- | ----------: |
|    1 | Hardcore          |         483 |
|    2 | Hard Rock         |         466 |
|    3 | Prog Rock         |         422 |
|    4 | Experimental      |         282 |
|    5 | Stoner Rock       |         201 |
|    6 | Goth Rock         |         198 |
|    7 | Industrial        |         191 |
|    8 | Alternative Rock  |         153 |
|    9 | Folk Rock         |         151 |
|   10 | Punk              |         108 |
|   11 | Ambient           |          94 |
|   12 | Psychedelic Rock  |          89 |
|   13 | Post Rock         |          88 |
|   14 | Symphonic Rock    |          76 |
|   15 | Dark Ambient      |          60 |

`Industrial` apparaît à la fois parmi les tags bruts rejetés (191 occurrences) et dans les jeux nettoyés (67 pochettes Discogs, 81 hybrides), car la règle distingue les chaînes. Le tag isolé `Industrial` n’appartient ni aux synonymes directs ni à la liste blanche des genres autonomes et est rejeté ; `Industrial Metal`, en revanche, porte le suffixe reconnu et est réduit à `Industrial`. Les effectifs conservés concernent donc les variantes reconnues, et non la conservation du tag isolé.

Quelques exemples illustrent les variations de labels d’un album à l’autre :

| Groupe          | Genres MA fixes dans `dataset_ml.json` | Exemples de labels Discogs par album                                                          |
| --------------- | -------------------------------------- | --------------------------------------------------------------------------------------------- |
| Made Of Hate    | Death, Groove, Metalcore               | _Bullet In Your Head_ : Death, Thrash ; _Out of Hate_ et _Pathogen_ : Death, Heavy            |
| Avalanch        | Heavy, Power                           | _Muerte Y Vida_ : Heavy ; _Eternal Flame_ : Heavy, Speed ; _La Llama Eterna_ : Power          |
| Crematory       | Death, Gothic                          | _Monument_ : Gothic ; _Awake_ : Death, Gothic                                                 |
| Eye Of Solitude | Death, Doom                            | _Sui Caedere_ : Death, Doom ; _Cenotaph_ : Doom                                               |
| Ektomorf        | Groove, Nu                             | _What Doesn't Kill Me..._ : Thrash ; _The Acoustic_ : Heavy, Thrash ; _Aggressor_ : Heavy     |
| Iron Mask       | Power                                  | _Black As Death_ : Speed, Symphonic ; _Diabolica_ : Power ; _Shadow Of The Red Baron_ : Heavy |
| Cephalectomy    | Death, Grindcore                       | _Eclipsing The Dawn_ : Black, Death ; _Dark Waters Rise_ et _Sign Of Chaos_ : Death           |
| Einherjer       | Viking                                 | _Odin Owns Ye All_ et _Aurora Borealis_ : Black, Viking ; _Blot_ : Viking                     |

Ces exemples illustrent une distinction de granularité et ne constituent pas une validation manuelle de la justesse sémantique de l’un ou l’autre référentiel.

# III. Pipeline de préparation, exploration et passation

## A. Pipeline de préparation

La collecte des pochettes, la récupération des métadonnées Discogs et la construction des jeux sont des étapes distinctes. Les scripts de génération et d’analyse employés pour ce volet sont résumés ci-dessous ; les scrapers en réseau sont des prérequis séparés et ne font pas partie de l’orchestration guidée.

| Étape / mode                         | Scripts                                                                                                    | Entrées principales                                                                                                         | Sorties                                                                          |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Collecte de pochettes Metal Archives | `data_collection/scrap_cover.py` (fonction de récupération appelée par `data_collection/enrich_covers.py`) | Métadonnées d’albums de `data/dataset.json`, pages Metal Archives                                                           | `data/covers/*.jpg` et chemins de pochettes ajoutés à `data/dataset.json`        |
| Collecte Discogs (réseau, séparée)   | `data_collection/discogs_scraper.py`                                                                       | Paires groupe-album issues de `data/dataset_ml.json`, pochettes locales et `data/bands_genres.json` ; jeton `DISCOGS_TOKEN` | Cache `data/discogs_raw.json`                                                    |
| Préparation MA (`ma`)                | `scripts/clean_genres.py`, puis `data_collection/dataset_ml.py`                                            | `data/bands_genres.json`, `data/covers/`                                                                                    | `data/bands_genres_cleaned.json`, `data/dataset_ml.json`                         |
| Préparation Discogs (`discogs`)      | `data_collection/discogs_dataset.py`                                                                       | `data/discogs_raw.json`, `data/covers/`                                                                                     | `data/dataset_discogs_cleaned.json`                                              |
| Préparation hybride (`hybrid`)       | `data_collection/hybrid_dataset.py`                                                                        | `data/dataset_ml.json`, `data/dataset_discogs_cleaned.json`, `data/covers/`                                                 | `data/dataset_hybrid.json`                                                       |
| Comparaison des taxonomies           | `scripts/compare_discogs_ma.py`                                                                            | `data/discogs_raw.json`, `data/dataset_ml.json`, `data/dataset_discogs_cleaned.json`                                        | Statistiques comparatives affichées dans la console                              |
| Statistiques et figures              | `scripts/genres_distribution.py`, `visualization/distribution.py`                                          | Un des trois JSON nettoyés                                                                                                  | Trois PNG dans `outputs/genres/`, `outputs/discogs/` ou `outputs/hybrid/`        |
| Orchestration locale                 | `run_pipeline.py`                                                                                          | Prérequis locaux du mode choisi ; `--dry-run` pour afficher les commandes prévues                                           | Enchaînement des scripts de préparation, comparaison et graphiques selon le mode |

`data_collection/scraper.py` est un collecteur distinct de paroles et n’intervient pas dans la génération des jeux de pochettes. `GUIDE_RUN_PIPELINE.md` précise que `run_pipeline.py` n’exécute pas de scraper réseau ; les étapes ML sont facultatives et requièrent une confirmation séparée.

## B. Figures de distribution disponibles

L’analyse des distributions repose sur les neuf figures suivantes, générées pour les trois jeux. Les liens Markdown sont relatifs à la racine du dépôt.

### Jeu Metal Archives (`dataset_ml.json`)

![Distribution des genres — Metal Archives](outputs/genres/genres_distribution.png)

![Nombre de genres par pochette — Metal Archives](outputs/genres/genres_per_cover.png)

![Cooccurrence des genres — Metal Archives](outputs/genres/genres_cooccurrence_pct.png)

### Jeu Discogs (`dataset_discogs_cleaned.json`)

![Distribution des genres — Discogs](outputs/discogs/genres_distribution.png)

![Nombre de genres par pochette — Discogs](outputs/discogs/genres_per_cover.png)

![Cooccurrence des genres — Discogs](outputs/discogs/genres_cooccurrence_pct.png)

### Jeu hybride (`dataset_hybrid.json`)

![Distribution des genres — hybride](outputs/hybrid/genres_distribution.png)

![Nombre de genres par pochette — hybride](outputs/hybrid/genres_per_cover.png)

![Cooccurrence des genres — hybride](outputs/hybrid/genres_cooccurrence_pct.png)

## C. Écarts entre données locales et snapshots d’expériences

Les expériences d’entraînement ayant été exécutées sur des snapshots antérieurs, leurs effectifs sont présentés distinctement des données disponibles au 17 décembre 2026. Ces jeux et splits ne sont pas interchangeables :

| Définition des labels                   | Données locales au 17/12/2026                                                                       | Snapshot d’entraînement documenté                                                                                         | Écart à interpréter                                                                                                                                                                                                                                                                                                                                 |
| --------------------------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| MA, labels par groupe                   | 14 217 pochettes, 25 genres                                                                         | EXP-CV-14→17 : 14 217 pochettes, 25 genres. EXP-CV-01→13 : ancien snapshot de 10 645 pochettes et 23 genres.              | Le fichier local `data/dataset_ml.json` coïncide avec le snapshot enrichi utilisé pour EXP-CV-14→17 (14 217 / 25).                                                                                                                                                                                                                   |
| Discogs, labels par album               | 13 033 pochettes, 20 genres                                                                         | EXP-CV-18→21 : 13 033 pochettes, 20 genres.                                                                               | Le fichier local `data/dataset_discogs_cleaned.json` coïncide avec le snapshot des runs (13 033 / 20). L’effectif 12 913 correspond aux entrées Discogs conservées dans le jeu hybride, avant ajout des replis MA.                                                                |
| Hybride, labels album avec repli groupe | 14 311 entrées, 20 genres ; 14 139 pochettes présentes localement, 172 chemins MA manquants         | EXP-CV-22→25 : 14 311 entrées, mais 14 139 images disponibles lors des runs ; 172 entrées MA sans image ont été filtrées. | Les 172 manquants sont tous des entrées `metal_archives` (1 398 − 172 = 1 226 images MA effectivement utilisables). `src/dataset.py` filtre silencieusement les chemins absents au chargement : l’effectif réellement entraîné est 14 139 images, et non 14 311 entrées.      |

Les effectifs MA et Discogs ci-dessus sont cohérents avec les fichiers locaux observés ; le jeu hybride contient 14 311 entrées, dont 12 913 issues de Discogs et 1 398 du repli MA. Les snapshots d’entraînement restent ceux décrits dans `CAHIER_DE_RECHERCHE.md`.

## D. Reproductibilité, CLI guidée et passation

- `run_pipeline.py` propose un mode `--dry-run` qui affiche les étapes prévues sans les exécuter. Une exécution normale peut générer ou remplacer des fichiers JSON et des PNG ; les modes de confirmation et les prérequis sont détaillés dans `GUIDE_RUN_PIPELINE.md`.
- Le guide distingue les modes MA, Discogs et hybride et précise que les scrapers réseau ne sont pas lancés par le runner. L’étape ML reste facultative et demande une confirmation distincte.
- `.env.example` fournit une variable `DISCOGS_TOKEN` vide. Le jeton utilisé pour l’API Discogs doit être conservé dans `.env`, ignoré par Git selon `.gitignore`.
- `.gitignore` exclut notamment les pochettes, les jeux locaux `bands_genres*.json`, `dataset_ml.json`, `discogs_raw.json` et `dataset_discogs_cleaned.json`, ainsi que `results/`, `archives/` et les poids de modèles. `data/dataset_hybrid.json` est localement présent et non suivi sur la branche courante, tout en existant dans l’historique d’une autre branche ; cette situation doit être vérifiée avant tout commit.
- `requirements.txt` ne comprend pas `torch`, `torchvision` ni `transformers`. `iterative-stratification` est facultative pour le split et `plotly` pour certaines visualisations interactives ; les versions effectivement utilisées doivent accompagner les artefacts ML.
- Pour assurer la passation, l’archive Nuage réunit les checkpoints nécessaires aux ensembles, les fichiers de seuils, les logs complets, les rapports d’évaluation, les probabilités de validation/test lorsqu’elles existent et les figures d’évaluation : https://nuage-21.insa-rouen.fr/index.php/apps/files/files/35936067?dir=/PAO-MetalMining.

# IV. Protocole ML et métriques

## A. Formulation multi-label

Pour une image $i$ et un genre $c$, le réseau produit un logit $z_{ic}$ puis une probabilité indépendante :

$$
p_{ic} = \sigma(z_{ic}) = \frac{1}{1 + e^{-z_{ic}}}
$$

Une décision positive au seuil fixe est prise lorsque $p_{ic} \geq 0,50$. Le protocole du cahier compare aussi des seuils calibrés par genre sur le jeu de validation : grille de 0,10 à 0,80, pas de 0,02, avec un minimum de trois positifs et un défaut à 0,50. Ces deux modes sont rapportés séparément ; les seuils calibrés ne sont pas choisis sur le test.

La métrique F1 dérive de la précision $P$ et du rappel $R$ :

$$
F_1 = 2\,\frac{P R}{P + R}
$$

Le F1 micro agrège les vrais positifs, faux positifs et faux négatifs avant le calcul ; le F1 macro calcule le F1 séparément pour chaque genre puis en fait la moyenne non pondérée. L’AUC macro est la métrique de classement principale pour ne pas laisser les classes fréquentes dominer seules l’analyse ; les AUC micro/pondérée et les F1 servent de compléments. Une AUC ne dépend pas d’un seuil de décision ; un F1, oui.

## B. Perte, architecture et hyperparamètres

La classe `CoverEmbeddingClassifier` sépare l’extraction des caractéristiques de la classification : `extract_embeddings(x)` renvoie le vecteur du backbone, puis une tête MLP personnalisée produit un logit par genre. Pour ConvNeXt-Base, l’embedding a 1 024 dimensions ; pour DINOv2 ViT-B/14, 768. La tête applique dropout, une couche linéaire de 512 unités, GELU, dropout puis une couche de sortie de dimension égale au nombre de genres. ConvNeXt fournit la baseline supervisée ; DINOv2 est évalué avec le backbone gelé puis avec un ou quatre blocs dégelés.

La baseline contrôlée compare `BCEWithLogitsLoss` à l’Asymmetric Loss (ASL). Pour l’implémentation de `src/asymmetric_loss_multi.py`, $p=\sigma(z)$ et $q=\min(1,1-p+m)$ avec $m=0,05$. Pour une cible $y\in\{0,1\}$, la perte élémentaire est :

$$
\ell_{\mathrm{ASL}}(z,y) = -\left[y\log(\max(p,\varepsilon)) + (1-y)\log(\max(q,\varepsilon))\right](1-p_t)^{\gamma_y}
$$

avec $p_t=yp+(1-y)q$ et $\gamma_y=y\gamma_{\mathrm{pos}}+(1-y)\gamma_{\mathrm{neg}}$. Le facteur focal est détaché du graphe ; la réduction est la moyenne sur le batch et les classes. La configuration ASL retenue dans les expériences principales est $\gamma_{\mathrm{pos}}=1$, $\gamma_{\mathrm{neg}}=4$, $m=0,05$.

| Paramètre                                          | Valeur documentée                                                                                                                                                                                                                                                                |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Prétraitement d’évaluation                         | `SquarePad` → `Resize(224, 224)` → `ToTensor` → normalisation ImageNet, identique pour validation et test                                                                                                                                                                        |
| Augmentations du train (EXP-CV-05 et re-baselines) | `SquarePad` → `RandomResizedCrop(224, scale=(0,85, 1,0))` → `ColorJitter(brightness=0,2, contrast=0,2, saturation=0,2, hue=0,02)` → `RandomAffine(degrees=5, translate=(0,03, 0,03), scale=(0,95, 1,05))` → `ToTensor` → normalisation ImageNet ; pas de retournement horizontal |
| Taille de batch                                    | 32                                                                                                                                                                                                                                                                               |
| Optimiseur                                         | AdamW, `weight_decay=1e-2`                                                                                                                                                                                                                                                       |
| Précision mixte                                    | AMP bfloat16 sur CUDA                                                                                                                                                                                                                                                            |
| Époques et arrêt                                   | 15 époques maximum ; patience 3 sur l’AUC macro de validation, meilleur checkpoint conservé                                                                                                                                                                                      |
| Workers des chargeurs                              | 4 pour l’entraînement augmenté et 2 pour validation ; les chargeurs d’évaluation documentés utilisent 2                                                                                                                                                                          |
| Taux d’apprentissage                               | ConvNeXt contrôlé : `1e-4` pour la tête aux époques 1–3, puis `5e-6` après dégel complet à l’époque 4. DINOv2 : `1e-4` constant pour la tête et les blocs dégelés dans les configurations correspondantes.                                                                       |
| Matériel de référence                              | Intel Core Ultra 7 255HX, 32 Go RAM, NVIDIA RTX 5070 Laptop avec 8 Go VRAM ; la mémoire vidéo constitue la contrainte principale.                                                                                                                                                |

Les augmentations ne s’appliquent qu’au train ; les transformations de validation et de test restent déterministes. Le script `src/evaluate.py` utilise `architecture="convnext-base"` par défaut, tout comme `src/umap_embeddings.py`. Les références DINOv2 doivent donc être chargées en précisant `architecture="dinov2-base"` afin d’éviter une évaluation avec une architecture incompatible.

L’environnement de reproduction observé au 17 décembre 2026 est Python 3.12.10, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Transformers 4.48.3 et CUDA 12.8. Ces versions ne sont pas fixées dans `requirements.txt` et doivent accompagner les checkpoints archivés sur Nuage.

Concernant l’ASL, l’implémentation retenue applique $\gamma_{\mathrm{neg}}=4$, $\gamma_{\mathrm{pos}}=1$ et $m=0,05$. La valeur $\gamma_{\mathrm{pos}}=0$, proposée dans la formulation initiale de Ridnik et al., a été testée (EXP-CV-10) puis écartée : elle modifie l’équilibre entre positifs et négatifs sans améliorer l’AUC macro sur le snapshot considéré.

Les ensembles de deux variantes DINOv2 calculent la moyenne arithmétique des probabilités par genre :

$$
p_{\mathrm{ens}} = \frac{p_{12} + p_4}{2}
$$

## C. Split, sélection et comparabilité

Le cahier décrit un split multi-label déterministe de l’ordre de 80/10/10 avec `random_state=42` (repli `train_test_split` si `iterative-stratification` est indisponible). Le split est figé au sein d’une définition donnée de labels ; changer de jeu ou de labels entraîne un nouveau split avec la même graine.

**Règle d’interprétation :** les comparaisons expérimentales ne sont valides qu’à l’intérieur d’une même définition de labels et d’un même split. Les chiffres MA, Discogs et hybrides sont présentés en blocs distincts ; les comparer directement comme un classement de modèles serait méthodologiquement incorrect. Les comparaisons inter-jeux du cahier restent des lectures descriptives, pas des expériences contrôlées.

# V. Progression et résultats ML

Les résultats ci-dessous sont ceux consignés dans la synthèse expérimentale de `CAHIER_DE_RECHERCHE.md`. Les colonnes de F1 distinguent explicitement le seuil fixe de 0,50 des seuils calibrés. Les comparaisons sont organisées par définition de labels et par split.

## A. Ancien snapshot MA : baseline, perte, augmentations et DINOv2

Les EXP-CV-01→13 concernent l’ancien `dataset_ml` : 10 645 pochettes et 23 genres associés au groupe. EXP-CV-01/02 sont des essais historiques dont certains paramètres exacts ne sont pas consignés ; EXP-CV-03/04 constituent la comparaison contrôlée BCE/ASL, avec split et protocole documentés.

- **BCE puis ASL.** Entre EXP-CV-03 et EXP-CV-04, l’ASL fait passer l’AUC macro test de 0,691 à 0,748 et le F1 macro fixe de 0,069 à 0,193. À seuil fixe, le gain macro vient avec beaucoup plus de faux positifs et une baisse de précision micro ; en seuils calibrés, les vrais positifs sont quasi identiques, mais l’AUC macro progresse de 0,057 et le F1 macro de 0,159 à 0,210.
- **Augmentations train (EXP-CV-05).** Le résultat satisfait les critères fixés avant l’expérience : AUC macro 0,755 et F1 micro calibré 0,358. L’analyse des comptes nuance ce constat : au seuil fixe, les TP passent de 1 254 à 1 300, mais les FP augmentent de 328 et la précision micro baisse de 0,228 à 0,221 ; avec les seuils calibrés, les TP augmentent de 56, les FP de 306 et la précision micro baisse de 0,274 à 0,262. Le gain relève donc surtout du rappel, au prix de faux positifs supplémentaires et d’une précision micro plus faible. La configuration augmentée a néanmoins été retenue au regard des gains d’AUC et de F1 macro documentés.
- **DINOv2.** Le backbone gelé (EXP-CV-06) atteint 0,717 d’AUC macro ; le dégel du dernier bloc (EXP-CV-07) atteint 0,784, puis le dégel des quatre derniers blocs (EXP-CV-09) 0,797. L’échec du dégel complet à LR uniforme `1e-4` (EXP-CV-08 : 0,619) ne permet pas de conclure à un nombre excessif de blocs : la profondeur et le taux d’apprentissage n’ont pas été dissociés dans cette configuration. Le repli à quatre blocs (EXP-CV-09) est validé. L’ensemble des configurations à un et quatre blocs dégelés (EXP-CV-12) donne 0,813 sur cet ancien snapshot.
- **Pistes écartées.** EXP-CV-10 (`gamma_pos=0`) est écartée ; EXP-CV-11 (`gamma_neg=2`) est non concluante et abandonnée ; l’ajout de ConvNeXt à l’ensemble (EXP-CV-13) n’est pas retenu. Le cahier indique que les expériences préalables de scheduler et de réglage de taux d’apprentissage évoquées oralement n’ont pas été retrouvées et ne sont donc pas comptabilisées comme réalisées.

## B. Résultats par définition de labels et par split

Les quatre tableaux sont séparés pour distinguer visiblement les jeux et leurs splits. Les métriques ne doivent être comparées qu’à l’intérieur de chaque tableau.

### 1. Ancien `dataset_ml` — 10 645 pochettes, 23 genres, labels par groupe

| Expérience    | Modèle / configuration                                        | AUC micro | AUC macro | AUC pondérée | F1 macro fixe | F1 macro calibré | F1 micro fixe | F1 micro calibré |
| ------------- | ------------------------------------------------------------- | --------: | --------: | -----------: | ------------: | ---------------: | ------------: | ---------------: |
| EXP-CV-01     | BCE, fine-tuning complet historique                           |     0,849 |     0,724 |        0,736 |         0,131 |            0,195 |         0,362 |            0,335 |
| EXP-CV-02     | BCE, dégel partiel historique                                 |     0,848 |     0,712 |        0,718 |         0,097 |            0,186 |         0,317 |            0,309 |
| EXP-CV-03     | BCE contrôlée, linear probing puis fine-tuning complet        |     0,855 |     0,691 |        0,736 |         0,069 |            0,159 |         0,269 |            0,403 |
| EXP-CV-04     | ASL contrôlée, sans augmentation                              |     0,863 |     0,748 |        0,749 |         0,193 |            0,210 |         0,350 |            0,361 |
| EXP-CV-05     | ASL et augmentations train                                    |     0,867 |     0,755 |        0,754 |         0,205 |            0,230 |         0,345 |            0,358 |
| EXP-CV-06     | DINOv2 gelé, ASL et augmentations                             |     0,847 |     0,717 |        0,720 |         0,196 |            0,214 |         0,314 |            0,319 |
| EXP-CV-07     | DINOv2, bloc 12 dégelé                                        |     0,877 |     0,784 |        0,780 |         0,217 |            0,256 |         0,355 |            0,373 |
| EXP-CV-08     | DINOv2, dégel complet, écartée                                |     0,827 |     0,619 |        0,645 |         0,106 |            0,145 |         0,285 |            0,212 |
| EXP-CV-09     | DINOv2, quatre derniers blocs dégelés                         |     0,874 |     0,797 |        0,789 |         0,232 |            0,278 |         0,353 |            0,383 |
| EXP-CV-10     | DINOv2 quatre blocs, `gamma_pos=0`, écartée                   |     0,880 |     0,789 |        0,786 |         0,199 |            0,256 |         0,303 |            0,384 |
| EXP-CV-11     | DINOv2 quatre blocs, `gamma_neg=2`, non concluante            |     0,877 |     0,785 |        0,778 |         0,153 |            0,253 |         0,438 |            0,356 |
| **EXP-CV-12** | **Ensemble EXP-CV-07 + EXP-CV-09 — référence de ce snapshot** | **0,889** | **0,813** |    **0,804** |     **0,242** |        **0,305** |     **0,372** |        **0,405** |
| EXP-CV-13     | Ensemble à trois avec ConvNeXt, non retenu                    |     0,891 |     0,814 |        0,805 |         0,242 |            0,287 |         0,376 |            0,382 |

### 2. `dataset_ml` enrichi — 14 217 pochettes, 25 genres, labels par groupe

| Expérience    | Modèle / configuration                                 | AUC micro | AUC macro | AUC pondérée | F1 macro fixe | F1 macro calibré | F1 micro fixe | F1 micro calibré |
| ------------- | ------------------------------------------------------ | --------: | --------: | -----------: | ------------: | ---------------: | ------------: | ---------------: |
| EXP-CV-14     | ConvNeXt                                               |     0,881 |     0,759 |        0,766 |         0,184 |            0,215 |         0,353 |            0,347 |
| EXP-CV-15     | DINOv2, bloc 12 dégelé                                 |     0,891 |     0,799 |        0,787 |         0,206 |            0,241 |         0,365 |            0,417 |
| EXP-CV-16     | DINOv2, quatre blocs dégelés                           |     0,894 |     0,796 |        0,794 |         0,215 |            0,249 |         0,375 |            0,400 |
| **EXP-CV-17** | **Ensemble EXP-CV-15 + EXP-CV-16 — référence globale** | **0,901** | **0,817** |    **0,807** |     **0,233** |        **0,255** |     **0,388** |        **0,436** |

### 3. `dataset_discogs_cleaned` — 13 033 pochettes, 20 genres, labels par album

| Expérience    | Modèle / configuration                                 | AUC micro | AUC macro | AUC pondérée | F1 macro fixe | F1 macro calibré | F1 micro fixe | F1 micro calibré |
| ------------- | ------------------------------------------------------ | --------: | --------: | -----------: | ------------: | ---------------: | ------------: | ---------------: |
| EXP-CV-18     | ConvNeXt                                               |     0,877 |     0,767 |        0,769 |         0,201 |            0,245 |         0,363 |            0,403 |
| EXP-CV-19     | DINOv2, bloc 12 dégelé                                 |     0,881 |     0,801 |        0,783 |         0,211 |            0,233 |         0,354 |            0,398 |
| EXP-CV-20     | DINOv2, quatre blocs dégelés                           |     0,882 |     0,785 |        0,789 |         0,232 |            0,249 |         0,380 |            0,418 |
| **EXP-CV-21** | **Ensemble EXP-CV-19 + EXP-CV-20 — référence Discogs** | **0,892** | **0,811** |    **0,804** |     **0,228** |        **0,271** |     **0,384** |        **0,408** |

### 4. `dataset_hybrid` — 14 311 entrées, 14 139 images disponibles lors des runs, 20 genres

| Expérience    | Modèle / configuration                                 | AUC micro | AUC macro | AUC pondérée | F1 macro fixe | F1 macro calibré | F1 micro fixe | F1 micro calibré |
| ------------- | ------------------------------------------------------ | --------: | --------: | -----------: | ------------: | ---------------: | ------------: | ---------------: |
| EXP-CV-22     | ConvNeXt                                               |     0,872 |     0,754 |        0,767 |         0,222 |            0,232 |         0,359 |            0,403 |
| EXP-CV-23     | DINOv2, bloc 12 dégelé                                 |     0,879 |     0,785 |        0,788 |         0,217 |            0,263 |         0,354 |            0,385 |
| EXP-CV-24     | DINOv2, quatre blocs dégelés                           |     0,876 |     0,783 |        0,789 |         0,235 |            0,239 |         0,364 |            0,395 |
| **EXP-CV-25** | **Ensemble EXP-CV-23 + EXP-CV-24 — référence hybride** | **0,887** | **0,799** |    **0,803** |     **0,223** |        **0,271** |     **0,372** |        **0,425** |

Dans chaque snapshot, les meilleurs ensembles rapportés dépassent en AUC macro leurs membres individuels selon le split correspondant. Cette observation ne permet pas de classer les définitions de labels entre elles : leurs effectifs, annotations et splits diffèrent.

Sur les genres rares (supports de test de l’ordre de 5 à 20 dans les tableaux par genre des rapports d’évaluation), la calibration améliore surtout le rappel au prix d’un nombre accru de faux positifs : l’AUC macro reste la métrique primaire pour suivre leur comportement, car le F1 à seuil calibré reste instable lorsque le support est faible.

**Cohérence des comptes binaires.** Les quatre comptes TP/FP/FN/TN portent sur des décisions genre-image et non sur des images : leur somme vaut $N_{\text{images}}\times C$, où $C$ est le nombre de genres du snapshot (25 pour `dataset_ml` enrichi, 20 pour Discogs et hybride). Par exemple, `EXP-CV-17` totalise $1\,793+5\,193+458+27\,656=35\,100=1\,404\times25$ décisions ; le facteur 1 404 est un nombre de variables genre-image par image au sens du comptage binaire, et non un nombre d’images de test. Pour le snapshot Discogs, `EXP-CV-18` totalise $1\,499+5\,018+375+30\,588=37\,480=1\,874\times20$ décisions. L’effectif de test des rapports d’évaluation Discogs est bien 1 874 images, y compris pour EXP-CV-19 et EXP-CV-20 ; la valeur « 1 300 images » relevée dans un brouillon du cahier est écartée au profit des `evaluate_*.txt` archivés.

Dans les tableaux de synthèse, les métriques des expériences individuelles (EXP-CV-14→16, 18→20, 22→24) sont reprises des `evaluate_*.txt` archivés ; les rapports `ensemble_report.txt` servent uniquement à documenter les comptes TP/FP/FN/TN et les métriques des ensembles EXP-CV-17, EXP-CV-21 et EXP-CV-25. Les descriptions détaillées et la synthèse du cahier concordent sur les hyperparamètres des deux variantes ASL : EXP-CV-10 modifie `gamma_pos` de 1 à 0 en gardant `gamma_neg=4` et `clip=0,05` ; EXP-CV-11 modifie `gamma_neg` de 4 à 2 en gardant `gamma_pos=1` et `clip=0,05`.

## C. Figures d’évaluation ML

Les tableaux de résultats résument les métriques consignées dans le cahier de recherche. Les figures d’évaluation ci-dessous proviennent des artefacts locaux de l’archive `archives/2026_12_10_results_dinov2_phaseb_ml_v2/` et ont été copiées dans `outputs/ml/` pour être versionnées avec le rapport. Elles concernent le membre EXP-CV-15 de l’ensemble de référence EXP-CV-17 ; les seuils calibrés sont calculés sur la validation, jamais sur le test.

![Courbes ROC — membre EXP-CV-15 de l’ensemble de référence](outputs/ml/exp17_auc_roc.png)

![Matrice de confusion multi-label au seuil fixe 0,50 — EXP-CV-15](outputs/ml/exp17_mcm_fixed.png)

![Matrice de confusion multi-label avec seuils calibrés — EXP-CV-15](outputs/ml/exp17_mcm_calibrated.png)

![Comparaison des métriques aux seuils fixe et calibré — EXP-CV-15](outputs/ml/exp17_metrics_bars.png)

![Projection UMAP 2D des embeddings — EXP-CV-15](outputs/ml/exp17_umap_2d.png)

# VI. Analyse critique et limites méthodologiques

1. **Granularité et bruit des labels.** Les labels MA par groupe peuvent mal représenter un album particulier ou une évolution de discographie. Discogs est au niveau de l’album, mais ses styles collaboratifs sont parfois génériques, absents ou rejetés par le nettoyage. L’hybride combine deux sources et donc deux sémantiques de labels.
2. **Snapshots non identiques.** Les jeux actuellement disponibles ne correspondent pas exactement aux données de plusieurs entraînements. Les tableaux de résultats conservent les effectifs de leurs snapshots, tandis que les données au 17 décembre 2026 sont présentées séparément. Les 172 images absentes lors des entraînements hybrides sont présentes dans le jeu de pochettes disponible aujourd’hui.
3. **Fuite potentielle entre groupes.** Le split est fait par pochette, pas par groupe. Le même groupe peut apparaître en entraînement et en test ; le modèle peut reconnaître logo ou identité visuelle d’un groupe. Les performances ne mesurent donc pas directement la généralisation à des groupes jamais vus. Le cahier propose un audit séparé par groupe, sans remplacer le split historique des comparaisons internes.
4. **Déséquilibre des classes et petits supports.** Les genres les moins fréquents ont peu d’exemples en validation/test ; leurs AUC, F1 et seuils calibrés sont plus instables. Le cahier rapporte un déséquilibre historique de 74:1 sur le premier snapshot et souligne la sensibilité de certains genres rares.
5. **Validation utilisée pour deux décisions.** La validation sert à l’early stopping et à la calibration des seuils. Le test reste hors de ces choix selon le protocole documenté, mais les seuils validés peuvent être optimistes sur la validation.
6. **Variabilité des entraînements.** Une seule seed d’entraînement est utilisée par configuration ; le split a une graine fixe, mais le cahier précise qu’il n’y a pas de seed globale fixée pour l’entraînement. Les petites différences de métriques ne doivent pas être surinterprétées.
7. **Seuils et objectifs différents.** Le seuil 0,50 et les seuils calibrés définissent des points de fonctionnement différents. Une hausse du rappel ou du F1 à un seuil donné peut s’accompagner de faux positifs et d’une précision plus faible ; la décision finale sur EXP-CV-05 conserve les augmentations au regard des gains d’AUC et de F1 macro, malgré la hausse des FP et la baisse de précision micro documentées. Les AUC évaluent le classement indépendamment du seuil.
8. **Reproductibilité logicielle et artefacts.** Les checkpoints, logs complets et figures d’évaluation sont conservés dans des archives locales non incluses dans le dépôt versionné. `torch`, `torchvision` et `transformers` ne figurent pas dans `requirements.txt` ; les versions effectivement utilisées (Python 3.12.10, torch 2.11.0+cu128, torchvision 0.26.0+cu128, transformers 4.48.3, CUDA 12.8) accompagnent les archives d’expériences. Les poids, archives et visualisations interactives HTML restent sur Nuage ; seules les figures PNG sélectionnées sont versionnées.
9. **Provenance des résultats.** Les métriques des tableaux ont été confrontées aux rapports d’évaluation archivés (`archives/**/evaluate_*.txt` et `ensemble_report.txt`). Les écarts d’arrondi entre rapports individuels et rapports d’ensemble (par exemple EXP-CV-15 et EXP-CV-16) sont documentés par la règle de source énoncée en V.B ; les verdicts du cahier restent inchangés.

# VII. Conclusion et perspectives

Le semestre a fait évoluer le travail d’une baseline supervisée et de labels MA par groupe vers plusieurs protocoles comparés sur des labels MA enrichis, Discogs par album et hybrides. Dans chacun des snapshots, l’ensemble de deux variantes DINOv2 améliore l’AUC macro par rapport aux modèles individuels selon les résultats consignés ; cela ne rend pas les ensembles de snapshots différents directement comparables.

Le cahier désigne EXP-CV-17 comme référence globale sur le snapshot MA enrichi (AUC macro 0,817 ; F1 micro calibré 0,436). EXP-CV-21 est la référence interne Discogs (0,811 ; 0,408) et EXP-CV-25 la référence interne hybride (0,799 ; 0,425). Ces valeurs ne démontrent pas qu’une définition de labels est intrinsèquement meilleure qu’une autre : chaque dataset a son propre split et son propre snapshot.

Les prolongements prioritaires sont un split par groupe pour tester la généralisation, plusieurs seeds pour quantifier la variabilité, la validation des labels album par album et l’archivage complet des environnements, checkpoints, seuils, logs et figures sur Nuage. Les pistes de nouvelles têtes multi-label, de backbones et résolutions supplémentaires mentionnées dans le cahier restent des propositions, non des résultats de ce semestre.

# VIII. Sources

## A. Documents, code et fichiers de référence

- `CAHIER_DE_RECHERCHE.md` : protocoles, résultats EXP-CV-01→25, limites et bibliographie de vision par ordinateur.
- `README.md`, `GUIDE_RUN_PIPELINE.md`, `run_pipeline.py`, `.env.example`, `.gitignore` et `requirements.txt` : données, pipeline guidée, configuration locale et dépendances.
- `data_collection/scrap_cover.py`, `data_collection/enrich_covers.py`, `data_collection/discogs_scraper.py`, `data_collection/scraper.py` : collecte des pochettes, enrichissement, API Discogs et collecteur de paroles distinct.
- `data_collection/dataset_ml.py`, `data_collection/discogs_dataset.py`, `data_collection/hybrid_dataset.py` : construction des jeux de données.
- `utils/genres_processing.py` : normalisation, statistiques et fusion des genres rares.
- `scripts/clean_genres.py`, `scripts/compare_discogs_ma.py`, `scripts/genres_distribution.py`, `visualization/distribution.py` : nettoyage, comparaison et visualisation des données.
- `src/dataset.py`, `src/models.py`, `src/asymmetric_loss_multi.py`, `src/train.py`, `src/train_dinov2.py`, `src/train_dinov2_phaseb.py`, `src/train_dinov2_4blocks.py`, `src/ensemble_dinov2.py`, `src/evaluate.py`, `src/umap_embeddings.py` : chargement, architectures, entraînement, inférence et évaluation ML.

## B. Références scientifiques et sources de données

1. Liu, Z. et al., “A ConvNet for the 2020s”, CVPR 2022. <https://arxiv.org/abs/2201.03545>
2. Ridnik, T. et al., “Asymmetric Loss for Multi-Label Classification”, ICCV 2021. <https://arxiv.org/abs/2009.14119>
3. Oquab, M. et al., “DINOv2: Learning Robust Visual Features without Supervision”, TMLR 2024 (arXiv 2023). <https://arxiv.org/abs/2304.07193>
4. Dosovitskiy, A. et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale”, ICLR 2021. <https://arxiv.org/abs/2010.11929>
5. Cubuk, E. D. et al., “RandAugment: Practical Automated Data Augmentation with a Reduced Search Space”, NeurIPS 2020. <https://arxiv.org/abs/1909.13719>
6. Shorten, C. & Khoshgoftaar, T. M., “A Survey on Image Data Augmentation for Deep Learning”, Journal of Big Data 6:60, 2019. <https://doi.org/10.1186/s40537-019-0197-0>
7. Li, J., Pan, J., Toh, K.-C. & Zhou, P., “Towards Understanding Why Data Augmentation Improves Generalization”, arXiv:2502.08940, 2025. <https://arxiv.org/abs/2502.08940>
8. Encyclopaedia Metallum / Metal Archives. <https://www.metal-archives.com/>
9. Discogs API. <https://www.discogs.com/developers>
