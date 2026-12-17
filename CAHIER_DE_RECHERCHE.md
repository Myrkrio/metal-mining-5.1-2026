# Cahier de recherche — Classification multi-label de pochettes (CV)

> **Projet :** PAO Metal Mining (INSA Rouen) — classification multi-label de pochettes d'albums metal par genre (`src/`, ConvNeXt et DINOv2).
> **Créé le :** 8 décembre 2026.
> **Modèle de référence actuel (référence globale) :** **ensemble EXP-CV-15 + EXP-CV-16** (moyenne 0,5/0,5 des probabilités des deux DINOv2 — bloc 12 dégelé et 4 blocs dégelés — sur `dataset_ml` enrichi, 14 217 pochettes, 25 genres ; AUC macro test 0,817, F1 micro calibré 0,436 ; validée le 10/12/2026, voir EXP-CV-17 et la synthèse §2). Inférence par `src/ensemble_dinov2.py` avec les seuils `archives/2026_12_10_results_dinov2_ensemble_ml_v2/best_thresholds_ensemble.json`. Références internes aux autres définitions de labels : EXP-CV-21 (ensemble 19+20, `dataset_discogs_cleaned`, 0,811 / 0,408) et EXP-CV-25 (ensemble 23+24, `dataset_hybrid`, 0,799 / 0,425). `results/best_model.pth` local n'est pas un checkpoint de la référence : son hash `dafc80d5eec2` correspond à `archives/2026_12_14_results_convnext_hybrid/best_model.pth` (EXP-CV-22) ; le checkpoint EXP-CV-15 est `archives/2026_12_10_results_dinov2_phaseb_ml_v2/best_model_dinov2_phaseb.pth` (hash `cbbaa96acbfc`).
> **Provenance des labels (état au 14/12/2026) :** EXP-CV-01→13 portent sur l'ancien `dataset_ml` (10 645 pochettes, 23 genres) avec des genres **par artiste/groupe**, appliqués uniformément à toutes les pochettes du groupe ; EXP-CV-14→17 portent sur `dataset_ml` enrichi (14 217 pochettes, 25 genres) avec la même règle (`data/bands_genres_cleaned.json` → `data_collection/dataset_ml.py:27-66`). EXP-CV-18→21 utilisent des genres **par pochette** issus des styles Discogs (`data/dataset_discogs_cleaned.json`, 13 033 pochettes, 20 genres) ; EXP-CV-22→25 utilisent un jeu **hybride** Discogs + Metal Archives (`data/dataset_hybrid.json`, généré localement et non versionné : 14 311 entrées, 20 genres, 14 139 pochettes présentes ; 172 entrées `metal_archives` sans cover sont filtrées par `get_dataloaders`, voir `src/dataset.py:196-201`). Les comparaisons ne sont valables qu'à l'intérieur d'une même définition de labels (voir synthèse §2).
> **Statut :** document vivant, mis à jour le 14/12/2026. Partie I = journal des expériences EXP-CV-01→25. Partie II = plan d'actions : II.1, II.2 et II.6 sont réalisés et intégrés aux re-baselines ; II.4 est clos sans gain ; la note « Étude de l'état de l'art » (09/12) reste non implémentée.

---

## 0. Mode d'emploi (conventions du cahier)

Ce document suit le format classique d'un **cahier de laboratoire / journal d'expériences** en ML :

1. **Une expérience = une entrée datée**, rédigée *avant* le run (hypothèse + protocole figé + critères de décision), puis complétée *après* le run (résultats + verdict). On ne réécrit jamais une entrée passée : on ajoute un correctif daté si nécessaire.
2. **Une seule variable modifiée à la fois** par rapport à la référence courante, sauf justification explicite dans l'entrée.
3. **Distinguer trois niveaux d'information** dans chaque entrée :
   - *Fait observé* (mesuré, archivé) ;
   - *Interprétation* ;
   - *À vérifier* (point non confirmé dans les archives).
4. **Traçabilité obligatoire** : chaque résultat renvoie à un dossier d'archives contenant au minimum le(s) checkpoint(s) (`best_model*.pth` ; pour un ensemble, les checkpoints des membres, sans `.pth` propre), `best_thresholds.json` ou `best_thresholds_ensemble.json`, les figures d'évaluation (`roc_auc_metric.png`, matrices de confusion, barres métriques), les UMAP quand produits, et le **log complet d'entraînement** (`train_*_full_log.txt`) ou d'inférence (`*_log.txt`, `ensemble_report.txt`) pour les ensembles. Le hash SHA-256 (12 premiers caractères) du(des) modèle(s) est consigné dans l'entrée.
5. **Métriques primaires** (comparaison entre runs) : AUC-ROC **macro** sur le test (pénalise l'oubli des genres rares) et F1 **macro** (seuil fixe 0.50 et seuils calibrés). Métriques secondaires : AUC micro/weighted, F1 micro/samples/weighted calibrés (garde-fou : ne pas dégrader les genres fréquents).
6. **Split figé à définition de labels égale** : la répartition train/val/test est déterministe (`random_state=42`, voir §1). Elle ne change pas entre expériences d'un même jeu de données ; un changement de jeu/définition de labels recalcule le split (même graine) et impose une comparaison interne au nouveau jeu, pas un arbitrage inter-jeux.
7. **Graines d'entraînement** (décision du 08/12/2026) : pas de seed global fixé dans `src/train.py`. Le split étant figé et val/test étant parcourus intégralement (`shuffle=False`), la variabilité résiduelle (ordre des batches train, init de la tête) est acceptée et considérée comme faible devant les écarts observés. Conséquence assumée : un run n'est pas reproductible au chiffre près ; les conclusions doivent reposer sur des écarts larges et cohérents, pas sur des différences de ±0.002.

### Gabarit d'entrée (à copier pour chaque future expérience)

```markdown
### EXP-CV-NN — Titre court (JJ/MM/AAAA)

- **Question / hypothèse :** …
- **Variable modifiée (une seule) :** … vs référence EXP-CV-XX
- **Protocole figé avant run :** modèle/backbone, loss (+ hyperparamètres), dégel,
  LR/scheduler, epochs/patience, batch, AMP, augmentations, split (inchangé : seed 42)
- **Critère de décision (avant run) :** ex. « garder si AUC macro test ≥ référence + 0,005 »
- **Résultats (test) :** tableau obligatoire, même forme pour toutes les expériences :

  | Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | EXP-CV-NN | … | … | … | … | … | … | … |

  suivi de la trajectoire validation (meilleure époque), du détail F1 (0,50 /
  calibré) micro/macro/weighted/samples et du tableau des comptes TP/FP/FN
  (modes fixe et calibré, référence comparée incluse) :

    | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
    |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Fixe 0,50 | EXP-CV-NN (référence) | … | … | … | … | … | … | … | … | … | … |
    | Calibré | EXP-CV-NN (référence) | … | … | … | … | … | … | … | … | … | … |
- **Artefacts :** `archives/<dossier>/` — modèle (hash …), seuils, figures, log
- **Verdict :** garder / écarter / à confirmer — justification en une phrase
- **Échec notable éventuel :** …
```

---

## 1. Protocole commun — référence historique des EXP-CV-01→05 (évolutions détaillées dans chaque entrée du registre §2)

| Élément | Valeur | Source dans le code |
|---|---|---|
| Dataset (Historique EXP-CV-01→13) | `data/dataset_ml.json` — 10 645 pochettes, **23 genres**, multi-label (4 768 items portent ≥ 2 genres). Voir registre §2 pour `dataset_ml` enrichi (14 217 / 25), `dataset_discogs_cleaned` (13 033 / 20) et `dataset_hybrid` (14 311 entrées / 20 genres, 14 139 pochettes présentes, non versionné) | `results/balance_analysis.json` ; registre §2 |
| Provenance des labels (état au 14/12/2026) | Labels **par artiste/groupe** pour EXP-CV-01→17 ; labels **par pochette** (Discogs) pour EXP-CV-18→21 ; labels **hybrides** Discogs + Metal Archives pour EXP-CV-22→25 (`data/dataset_hybrid.json`, généré localement, non versionné ; 172 entrées sans cover exclues). Détails dans le bandeau du document et le registre §2 | `data_collection/dataset_ml.py:27-66` ; `src/dataset.py:196-201` ; registre §2 |
| Déséquilibre | ratio max/min = **74,1×** (Death : 3 629 vs Pagan : 49) | `results/balance_analysis.json` |
| Split | ~80/10/10 stratifié multi-label (`MultilabelStratifiedShuffleSplit`, repli `train_test_split`), `random_state=42` | `src/dataset.py:53,60,64,158` |
| Prétraitement éval | `SquarePad` → `Resize(224,224)` → `ToTensor` → `Normalize` ImageNet — **identique train/val/test, aucune augmentation à ce jour** | `src/dataset.py:160-169` |
| Backbone | `facebook/convnext-base-224` (ConvNeXt-Base, embeddings 1024D) [1] | `src/models.py:17-23` |
| Tête | `Dropout(0,3) → Linear(1024→512) → GELU → Dropout(0,3) → Linear(512→23)` | `src/models.py:49-55` |
| Optimiseur | AdamW, `weight_decay=1e-2` ; batch 32 ; AMP bfloat16 sur CUDA | `src/train.py:34-39,46,109` |
| Matériel (08/12/2026) | Intel Core Ultra 7 255HX, 32 Go RAM, **RTX 5070 Laptop 8 Go**, ~663 Go libres sur 954 Go. Le facteur limitant est la VRAM (8 Go), pas le CPU/RAM | specs machine |
| Temps de référence mesuré | Époque linear probing ~65–86 s, époque full fine-tuning ~105–109 s ; train 15 époques ~25 min/run (hors validation/évaluation) | logs `archives/2026_12_08_results_bce|asymmetricloss/train_*_full_log.txt` |
| Sélection modèle | early stopping (patience 3) sur **AUC macro validation** ; sauvegarde du meilleur | `src/train.py:48,143-162` |
| Seuils de décision | fixe 0,50 vs **calibrés par genre sur la validation** (grille 0,10–0,80, pas 0,02, `min_pos=3`, défaut 0,50) | `src/evaluate.py:89-125,355-363` |
| Évaluation | AUC micro/macro/weighted ; F1 micro/macro/weighted/samples (fixe + calibré) ; matrices de confusion multi-label | `src/evaluate.py` |

*Mise à jour 14/12/2026 (cohérence) : le tableau ci-dessus décrit le protocole des expériences ConvNeXt EXP-CV-03→05. Les références ultérieures utilisent DINOv2 ViT-B/14 (768D, tête inchangée) : EXP-CV-09 (4 blocs dégelés) sur l'ancien `dataset_ml`, EXP-CV-17 (ensemble 15+16) sur `dataset_ml` enrichi — voir le registre §2. Les blocs dégelés et la loss propres à chaque entrée sont indiqués dans cette entrée, pas dans ce tableau historique.*

**Distribution des genres (total dataset, `balance_analysis.json`)** — classes critiques : Pagan 49, Nu 58, Industrial 89, Post 100, Avant-Garde 124, Viking 133, Stoner 144 (les 7 genres < 150 exemples ont ~10 % de cet effectif en test, soit quelques unités à une quinzaine : leurs AUC/F1 sont intrinsèquement bruités). À l'autre extrême : Death 3 629, Black 2 529, Power 1 538, Heavy 1 396, Thrash 1 307.

**Limites connues du protocole :**

- **Labels « par artiste », pas « par pochette » (limite majeure, précisée le 09/12/2026) :** `data_collection/dataset_ml.py:27-66` assigne à chaque pochette les genres du dictionnaire par groupe (`bands_genres_cleaned.json`). Conséquences : (1) bruit de label — un album peut s'écarter du genre habituel du groupe (évolution, projet parallèle, album acoustique...) sans que l'étiquette le reflète ; (2) le modèle peut apprendre à **reconnaître le groupe/logo** plutôt que des traits génériques de la pochette, ce que le split actuel ne pénalise pas (voir point suivant) ; (3) les plafonds observés (macro ~0,81 en ensemble) mélangent la difficulté intrinsèque de la tâche et ce bruit d'étiquettes. **Évolution effective (10/12 et 14/12/2026) :** des genres par pochette sont disponibles depuis le 10/12 (styles Discogs) puis sous forme hybride Discogs + Metal Archives le 14/12 ; les re-baselines dédiés sont EXP-CV-18→21 et EXP-CV-22→25, et la référence globale est EXP-CV-17 sur `dataset_ml` enrichi (EXP-CV-14→17). Les chiffres sur labels « par artiste » (EXP-CV-01→17) ne sont pas directement comparables à ceux des labels « par pochette »/hybrides (EXP-CV-18→25) : le split est recalculé à chaque définition de labels (`random_state=42`) et les verdicts sont internes à chaque jeu (voir synthèse §2).
- **Split par pochette, pas par groupe :** le split figé 42 (`src/dataset.py`, `MultilabelStratifiedShuffleSplit`) répartit les pochettes et non les groupes ; un même groupe peut donc apparaître en train, validation et test. Les scores courants peuvent être optimistes pour la généralisation à des groupes non vus. Un audit en annexe avec split par groupe (groupes de test jamais vus en train) est à prévoir dans le rapport, sans changer le split figé des comparaisons internes.
- 1 run par configuration dans les comparaisons contrôlées (pas de moyenne multi-seeds) — d'où la règle « écarts larges seulement » du §0.
- La calibration des seuils et la sélection du modèle utilisent **le même split de validation** : les seuils sont légèrement optimistes ; le test reste non vu, donc les métriques test restent honnêtes.
- Les fichiers d'archives des expériences historiques ne contiennent pas de log texte d'évaluation : les tableaux par genre des runs du 08/12 proviennent de la sortie console `evaluate.py`, dont seules les figures sont archivées. À corriger à l'avenir : archiver la sortie console d'évaluation (`evaluate_<run>.txt`) à chaque run.

---

## 2. Registre des expériences

> **Note de retrait (08/12/2026) — expériences LR/scheduler antérieures : non retrouvées, non retenues.**
> Les essais initiaux de réglage du LR et de scheduler évoqués sont introuvables dans les archives et non documentés. Décision consignée : faire **comme si ce travail n'avait jamais été fait**. Aucune expérience de scheduler n'a été réalisée dans celui-ci. Le réglage fin de la loss et l'éventuel scheduler restent donc à expérimenter sous ASL, une configuration à la fois, selon §II.4 et §II.6 — chaque essai devant faire l'objet d'une entrée EXP-CV-NN pré-remplie avant run. Si des traces antérieures sont un jour retrouvées (git, logs), elles feront l’objet d’une entrée rétrospective datée séparée, sans réécrire celle-ci.

### EXP-CV-01 — Full fine-tuning, BCE (expérience historique n°1)

| Paramètre | Valeur |
|---|---|
| Architecture | ConvNeXt-Base (`facebook/convnext-base-224`, 1024D) |
| Périmètre | Backbone complet + tête (full fine-tuning) |
| Loss | `BCEWithLogitsLoss` |
| AMP | bfloat16 sur CUDA |
| Seuils | fixe 0,50 vs calibrés sur val (0,10–0,80, pas 0,02, `min_pos=3`) |

**Résultats (test) :**

| Métrique (test) | Valeur |
|---|---|
| AUC-ROC micro / macro / weighted | 0,849 / **0,724** / 0,736 |
| F1 micro (0,50 / calibré) | 0,362 / 0,335 |
| F1 macro (0,50 / calibré) | 0,131 / 0,195 |
| F1 weighted (0,50 / calibré) | 0,318 / 0,381 |

- **Comptes TP/FP/FN (test, recalculés le 14/12/2026)** : inférence du modèle et des seuils archivés sur le test (1 059 images, 1 672 positifs), seuil fixe 0,50 et seuils calibrés propres au run. L'ancien `dataset_ml` (10 645 pochettes, 23 genres, non versionné) a été reconstitué à l'identique pour ce recalcul : génération par la logique de `data_collection/dataset_ml.py` avec le dictionnaire archivé `archives/bands_genres_cleaned.json` (5 218 artistes) sur `data/covers/` → 10 645 pochettes, 23 genres. Contrôle de fidélité : les AUC test des EXP-CV-01→05 sont reproduites à l'identique (3 décimales) et les comptes EXP-CV-04/05 recalculés sont identiques à ceux de l'addendum du 09/12/2026 ci-dessous (EXP-CV-05).

  | Mode | Run | TP | FP | FN | TN | P micro | R micro | F1 micro | P macro | R macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-01 | 516 | 662 | 1 156 | 22 023 | 0,438 | 0,309 | 0,362 | 0,154 | 0,124 | 0,131 |
  | Calibré | EXP-CV-01 | 910 | 2 849 | 762 | 19 836 | 0,242 | 0,544 | 0,335 | 0,162 | 0,347 | 0,195 |

- **Artefacts :** `archives/full-fine-tuned/` (`best_model.pth` hash `c3a00ef3b7e8…`, `best_thresholds_full_fined_tune.json`, `roc_auc_metric_full_fined_tune.png`, matrices de confusion, barres métriques, UMAP 3D HTML).
- **Source des chiffres :** tableau du 08/12/2026 ; les seuils et le modèle sont présents et vérifiables dans l'archive, mais aucun log d'entraînement/évaluation n'y est joint (**à vérifier** : config exacte — époques, LR, moment du dégel — non consignée).
- **Verdict (rétrospectif) :** meilleure des deux expériences historiques BCE.

### EXP-CV-02 — Dégel partiel, BCE (expérience historique n°2)

Même protocole qu'EXP-CV-01, sauf périmètre : **derniers blocs du backbone + tête** uniquement.

**Résultats (test) :**

| Métrique (test) | Valeur |
|---|---|
| AUC-ROC micro / macro / weighted | 0,848 / 0,712 / 0,718 |
| F1 micro (0,50 / calibré) | 0,317 / 0,309 |
| F1 macro (0,50 / calibré) | 0,097 / 0,186 |
| F1 weighted (0,50 / calibré) | 0,270 / 0,366 |

- **Comptes TP/FP/FN (test, recalculés le 14/12/2026, même session qu'EXP-CV-01, modèles et seuils archivés ; reconstitution du dataset et contrôle de fidélité : voir EXP-CV-01)** :

  | Mode | Run | TP | FP | FN | TN | P micro | R micro | F1 micro | P macro | R macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-01 | 516 | 662 | 1 156 | 22 023 | 0,438 | 0,309 | 0,362 | 0,154 | 0,124 | 0,131 |
  | Fixe 0,50 | EXP-CV-02 | 400 | 450 | 1 272 | 22 235 | 0,471 | 0,239 | 0,317 | 0,153 | 0,083 | 0,097 |
  | Calibré | EXP-CV-01 | 910 | 2 849 | 762 | 19 836 | 0,242 | 0,544 | 0,335 | 0,162 | 0,347 | 0,195 |
  | Calibré | EXP-CV-02 | 927 | 3 399 | 745 | 19 286 | 0,214 | 0,554 | 0,309 | 0,156 | 0,370 | 0,186 |

  Lecture au critère TP/FP/précision (EXP-CV-01 − EXP-CV-02) : en fixe, le full fine-tuning gagne TP +116 / FN −116 au prix de FP +212 et d'une précision micro plus faible (0,438 contre 0,471) — rappel supérieur, précision inférieure. En calibré, les comptes se resserrent (TP −17, FN +17) mais le dégel partiel paie FP +550 et une précision micro 0,214 contre 0,242 : à seuils propres, EXP-CV-01 reste devant en précision et en F1 des deux niveaux, cohérent avec le tableau de métriques ci-dessus.

- **Artefacts :** `archives/degel-partiel/` (`best_model.pth` hash `eb6ef065be4c…`, `best_thresholds_degel_partiel.json`, ROC, matrices, barres, UMAP 3D HTML). Mêmes réserves de traçabilité qu'EXP-CV-01.
- **Comparaison EXP-01 vs EXP-02 (deltas, full − partiel) :** AUC micro +0,001 ; macro +0,012 ; weighted +0,018 ; F1 micro +0,045 (fixe) / +0,026 (cal.) ; F1 macro +0,034 / +0,009 ; F1 weighted +0,048 / +0,015.
- **Interprétation :** le full fine-tuning domine le dégel partiel sur **toutes** les métriques, mais l'écart d'AUC micro est négligeable (+0,001) et l'écart macro modeste (+0,012) ; les écarts F1 à seuil fixe sont plus marqués. La calibration résorbe une partie de l'écart (≈ +0,009 en F1 macro calibré) sans l'inverser. Conclusion retenue : garder le dégel complet comme périmètre de référence.

### EXP-CV-03 — BCE contrôlée du 08/12/2026 (reproduction à protocole identique à EXP-CV-04)

- **But :** fournir la baseline BCE *strictement comparable* à ASL — même split, même tête, même séquence de dégel, mêmes époques.
- **Protocole :** linear probing époques 1–3 (LR 1e-4, tête seule), dégel complet début époque 4 (LR 5e-6), 15 époques max, patience 3, batch 32, AdamW (`weight_decay=1e-2`), AMP bfloat16 (`src/train.py:46-100`).
- **Trajectoire validation (AUC macro)** : 0,5763 (ep. 1) → 0,6673 (ep. 5) → 0,6996 (ep. 10) → **0,7105 (ep. 15, meilleur modèle)** — courbe encore croissante en fin d'entraînement. *Source : `archives/2026_12_08_results_bce/train_bce_full_log.txt`.*
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-03 | 0,855 | 0,691 | 0,736 | 0,269 | 0,403 | 0,069 | 0,159 |

- **Comptes TP/FP/FN (test, recalculés le 14/12/2026, modèles et seuils archivés ; reconstitution du dataset et contrôle de fidélité : voir EXP-CV-01)** :

  | Mode | Run | TP | FP | FN | TN | P micro | R micro | F1 micro | P macro | R macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-03 | 290 | 193 | 1 382 | 22 492 | 0,600 | 0,173 | 0,269 | 0,099 | 0,053 | 0,069 |
  | Calibré | EXP-CV-03 | 870 | 1 774 | 802 | 20 911 | 0,329 | 0,520 | 0,403 | 0,137 | 0,216 | 0,159 |

  Lecture vs EXP-CV-01 (même session de recalcul) : à seuil fixe, point de fonctionnement très conservateur (TP 290 contre 516, rappel micro 0,173, seulement 483 prédictions positives) ; en calibré, TP proche (870 contre 910) mais FP nettement inférieurs (1 774 contre 2 849), d'où un F1 micro calibré supérieur (0,403 contre 0,335) malgré une AUC macro plus faible — la calibration sur validation fait ici l'essentiel du travail.

- **Test :** AUC micro 0,855 / macro 0,691 / weighted 0,736 ; F1 fixe micro 0,269 / macro 0,069 ; F1 calibré micro 0,403 / macro 0,159 / weighted 0,369 / samples 0,398.
- **Artefacts :** `archives/2026_12_08_results_bce/` (modèle hash `21ff7ba4551b…`, seuils, ROC, 4 matrices, barres, UMAP 2D/3D, log complet).
- **Constat :** à seuil fixe 0,50, la BCE ne prédit positivement que 4 genres sur 23 (Black, Death, Heavy, Power, F1 > 0) ; ses seuils calibrés restent au défaut 0,50 pour 10 genres rares. La calibration relève les genres fréquents (F1 micro calibré 0,403, le meilleur des runs contrôlés) mais pas les rares.
- **Écart vs EXP-CV-01 (macro 0,724 → 0,691) :** protocole historique exact inconnu (cf. EXP-CV-01) + absence de seed train ; ne pas attribuer cet écart à une seule cause.

### EXP-CV-04 — AsymmetricLoss du 08/12/2026 (référence sans augmentation ; remplacée par EXP-CV-05 le 09/12/2026)

- **Hypothèse :** sur un dataset multi-label déséquilibré 74×, traiter positifs et négatifs asymétriquement (focalisation sur les négatifs difficiles, décalage de probabilité des négatifs faciles) améliore les genres rares sans dégrader les fréquents [2].
- **Variable modifiée :** loss uniquement — `AsymmetricLoss(gamma_pos=1, gamma_neg=4, clip=0,05)` (`src/train.py:56-80`) vs BCE d'EXP-CV-03. Tout le reste est identique.
- **Trajectoire validation (AUC macro)** : 0,6695 (ep. 1) → 0,7244 (ep. 5) → 0,7390 (ep. 10) → **0,7428 (ep. 15, meilleur modèle)**. *Source : `archives/2026_12_08_results_asymmetricloss/train_asymmetric_full_log.txt`.*
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-04 | 0,863 | 0,748 | 0,749 | 0,350 | 0,361 | 0,193 | 0,210 |

- **Comptes TP/FP/FN (test, recalculés le 14/12/2026, même session que la BCE EXP-CV-03, modèles et seuils archivés ; reconstitution du dataset et contrôle de fidélité : voir EXP-CV-01 ; les comptes des deux runs sont identiques à ceux de l'addendum EXP-CV-03/04/05 du 09/12/2026)** :

  | Mode | Run | TP | FP | FN | TN | P micro | R micro | F1 micro | P macro | R macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-03 | 290 | 193 | 1 382 | 22 492 | 0,600 | 0,173 | 0,269 | 0,099 | 0,053 | 0,069 |
  | Fixe 0,50 | EXP-CV-04 | 1 254 | 4 246 | 418 | 18 439 | 0,228 | 0,750 | 0,350 | 0,145 | 0,414 | 0,193 |
  | Calibré | EXP-CV-03 | 870 | 1 774 | 802 | 20 911 | 0,329 | 0,520 | 0,403 | 0,137 | 0,216 | 0,159 |
  | Calibré | EXP-CV-04 | 876 | 2 318 | 796 | 20 367 | 0,274 | 0,524 | 0,360 | 0,179 | 0,346 | 0,209 |

  Lecture au critère TP/FP/précision (ASL EXP-CV-04 − BCE EXP-CV-03) : en fixe, ASL relève massivement le point de fonctionnement (TP +964, FN −964, rappel macro 0,053 → 0,414) au prix de FP +4 053 et d'une précision micro divisée (0,600 → 0,228) — le gain macro (+0,124 de F1) est réel mais acheté en faux positifs. En calibré, TP quasi identiques (+6) : l'avantage ASL est un avantage de classement (AUC macro +0,057) et de répartition par genre (F1 macro 0,159 → 0,209, rappel macro 0,216 → 0,346), pas de volume de TP.

- **Test :** AUC micro 0,863 / macro 0,748 / weighted 0,749 ; F1 fixe micro 0,350 / macro 0,193 / weighted 0,357 ; F1 calibré micro 0,361 / macro 0,210 / weighted 0,393 / samples 0,363. Précision/rappel (recalculés le 09/12/2026 depuis le modèle et les seuils archivés, cf. analyse EXP-CV-05 ci-dessous) : fixe — micro P 0,228 / R 0,750, macro P 0,145 / R 0,414 ; calibré — micro P 0,274 / R 0,524, macro P 0,179 / R 0,346.
- **Artefacts :** `archives/2026_12_08_results_asymmetricloss/` (modèle hash `daa8be4e87ba…` — **identique à `results/best_model.pth`**, vérifié le 08/12 ; seuils, ROC, 4 matrices, barres, UMAP 2D/3D, log complet).
- **Lecture par genre (test, sortie `evaluate.py` du 08/12) :** gains d'AUC concentrés sur les genres rares — Pagan 0,617 (BCE 0,308), Viking 0,821 (0,565), Deathcore 0,805 (0,688), Post 0,832 (0,740), Avant-Garde 0,700 (0,607), Speed 0,778 (0,682). À seuil fixe, 17 genres sur 23 reçoivent des prédictions positives (contre 4 en BCE).
- **Verdict :** ASL retenue comme perte de référence. Avantage mesuré vs BCE contrôlée : AUC macro **+0,057**, F1 macro fixe **+0,124**, F1 macro calibré +0,051 ; seul le F1 micro/samples calibré recule (−0,042 / −0,035), porté par les genres fréquents. Écart large et cohérent par genre, donc retenu malgré l'absence de seed train et de réplication multi-seeds.
- **Note papier :** Ridnik et al. [2] utilisent `γ−=4, γ+=0, m=0,05` sur leurs benchmarks principaux ; notre `gamma_pos=1,0` s'en écarte — c'est un réglage à explorer (§II.4), pas une erreur.

### EXP-CV-05 — Augmentations légères train uniquement, ASL (09/12/2026)

- **Question / hypothèse :** des augmentations légères adaptées aux pochettes, appliquées au seul train, régularisent le modèle (10 645 images, 23 classes très déséquilibrées) et améliorent les genres rares, sans détruire les indices visuels (palette, typographie).
- **Variable modifiée (une seule) :** pipeline de transformation du train — `train_transform` séparée de `eval_transform` (val/test inchangés) dans `get_dataloaders()` (`src/dataset.py`) vs EXP-CV-04. Infrastructure associée tracée (non variable du modèle) : `num_workers` du loader train 2 -> 4 (`src/train.py`) pour absorber le coût PIL des augmentations.
- **Protocole figé avant run :** ConvNeXt-Base + tête inchangée, ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), linear probing époques 1-3 (LR 1e-4) puis dégel complet époque 4 (LR 5e-6), 15 époques max, patience 3, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16. Split inchangé (`random_state=42`). Augmentations train (PIL, avant `ToTensor`) : `SquarePad` -> `RandomResizedCrop(224, scale=(0,85, 1,0))` -> `ColorJitter(brightness=0,2, contrast=0,2, saturation=0,2, hue=0,02)` -> `RandomAffine(degrees=5, translate=(0,03, 0,03), scale=(0,95, 1,05))` -> `ToTensor` -> `Normalize` ImageNet. Pas de flip horizontal (logos/typographies préservés). Durée estimée : ~35-45 min de train.
- **Critère de décision (figé avant run) :** **concluant** si AUC macro test >= 0,753 (0,748 + 0,005) **et** F1 micro calibré >= 0,351 (chute max 0,01 vs EXP-CV-04). **Non concluant** sinon : revert du code d'augmentation (retour à la configuration EXP-CV-04, la plus fonctionnelle) et passage automatique à l'étape suivante du plan (§II.2 DINOv2).
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-05 | 0,867 | 0,755 | 0,754 | 0,345 | 0,358 | 0,205 | 0,230 |

- **Résultats :** 15/15 époques, sans early stopping. Trajectoire validation (AUC macro) : 0,6630 (ep. 1) → 0,7028 (ep. 3) → 0,7263 (ep. 5) → 0,7473 (ep. 10) → **0,7544 (ep. 15, meilleur modèle)** ; courbe encore croissante en fin de run sur le val. Durée train ~28-30 min (somme des elapsed tqdm par époque ; pas d'horodatage mural consigné). Test : AUC micro 0,867 / macro **0,755** / weighted 0,754 ; F1 fixe micro 0,345 / macro 0,205 / weighted 0,352 / samples 0,352 ; F1 calibré micro **0,358** / macro 0,230 / weighted 0,402 / samples 0,362. Deltas vs EXP-CV-04 : AUC macro +0,007, micro +0,004, weighted +0,005 ; F1 macro fixe +0,012, calibré +0,020 ; F1 micro fixe -0,005, calibré -0,003. Par genre (AUC test) : gains nets Pagan 0,728 (réf. 0,617), Viking 0,848 (0,821), Deathcore 0,828 (0,805), Speed 0,784 (0,778) ; reculs Avant-Garde 0,666 (0,700) et Post 0,810 (0,832) — effet global petit et hétérogène, pas uniforme.
- **Artefacts :** `archives/2026_12_09_results_augmentations/` (modèle hash SHA-256 `3ed666c76fe2…` — **identique à `results/best_model.pth`**, vérifié le 09/12 ; seuils calibrés 23 genres, ROC, 4 matrices de confusion, barres, UMAP 2D/3D PNG+HTML, `train_augmentations_full_log.txt` + log filtré par époque, `evaluate_augmentations.txt`, `umap_augmentations.txt`).
- **Verdict :** **concluant au sens du critère figé avant run** — AUC macro test 0,755 >= 0,753 requis et F1 micro calibré 0,358 >= 0,351 requis — **mais marge faible** (+0,002 au-dessus du seuil AUC ; 1 run, pas de réplication multi-seeds : l'écart +0,007 reste compatible avec la variabilité inter-runs). Si validée, EXP-CV-05 devient la nouvelle référence (augmentations conservées dans `src/dataset.py`, `num_workers=4` dans `src/train.py`) ; sinon, revert du code d'augmentation et restauration du modèle EXP-CV-04 depuis son archive, puis passage à §II.2.
- **Addendum du 09/12/2026 — Analyse TP/FP/FN et précision/rappel (critère TP/FP/précision) :** recalcul effectué sur le test (1 059 images, 1 672 positifs) avec les modèles et seuils archivés de chaque run, seuil fixe 0,50 et seuils calibrés propres à chaque run ; sortie complète par genre : `archives/2026_12_09_results_augmentations/analyse_tp_fp_fn_exp04_vs_exp05.txt`. Totaux :

  | Mode | Run | TP | FP | FN | TN | P micro | R micro | F1 micro | P macro | R macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-04 | 1 254 | 4 246 | 418 | 18 439 | 0,228 | 0,750 | 0,350 | 0,145 | 0,414 | 0,193 |
  | Fixe 0,50 | EXP-CV-05 | 1 300 | 4 574 | 372 | 18 111 | 0,221 | 0,778 | 0,345 | 0,143 | 0,445 | 0,205 |
  | Calibré | EXP-CV-04 | 876 | 2 318 | 796 | 20 367 | 0,274 | 0,524 | 0,360 | 0,179 | 0,346 | 0,209 |
  | Calibré | EXP-CV-05 | 932 | 2 624 | 740 | 20 061 | 0,262 | 0,557 | 0,357 | 0,193 | 0,393 | 0,230 |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **TP +46 (fixe) / +56 (calibré) et FN −46 / −56** (les deux sont le même mouvement, le support test étant fixe), **mais FP +328 (fixe) / +306 (calibré)** — la hausse des FP est ~6× celle des TP. La **précision micro baisse dans les deux modes** (fixe 0,228 → 0,221 ; calibré 0,274 → 0,262) et la précision macro fixe est quasi inchangée (0,145 → 0,143) ; seule la précision macro calibrée monte (0,179 → 0,193). Le gain d'EXP-CV-05 est donc un **gain de rappel** (micro +0,028 fixe / +0,033 calibré ; macro +0,031 / +0,047) **acheté par des faux positifs supplémentaires**, pas une amélioration de précision au niveau micro — c'est cohérent avec F1 micro fixe/calibré en léger recul (−0,005 / −0,003). À seuil fixe, les plus fortes hausses de FP : Power +90, Gothic +76, Heavy +72, Black +49, Doom +46 ; baisses : Thrash −29, Grindcore/Groove/Metalcore −18. En calibré (à interpréter avec prudence : le delta mélange modèle et choix de seuils sur validation), Avant-Garde +188 FP (seuil 0,40 très bas), Metalcore +96, Speed +78, compensés par Nu −119 et Stoner −131. **Conclusion de l'addendum : au critère TP/FP/précision micro, EXP-CV-05 n'est pas concluante, quand bien même elle satisfait le critère AUC macro figé avant run. Décision finale (valider / rejeter / répliquer) restée en suspens.**
- **Décision du 09/12/2026 (revue de littérature) : augmentation conservée — EXP-CV-05 devient la référence.** Revue : les CNN exigent de gros volumes pour éviter le surapprentissage et l'augmentation (géométrique + chromatique préservant les labels) est la réponse standard côté données aux jeux limités [8] ; crop aléatoire et jitter améliorent la généralisation en retirant partiellement des traits sémantiques et en durcissant la tâche, ce qui force des traits plus robustes [9] ; l'augmentation automatique de type RandAugment confirme l'effet bénéfique en classification d'images [5]. Réserve de [8] prise en compte : les transformations chromatiques peuvent détruire un signal couleur — nos réglages sont doux (teinte 0,02, saturation ±0,2) et géométriquement prudents (pas de flip, logos préservés). Convergences avec les mesures : AUC validation +0,0116, AUC test en hausse sur micro/macro/weighted, F1 macro en hausse aux deux seuils, rappel en hausse ; la hausse des FP à seuil fixe se lit comme un déplacement du point de fonctionnement (probabilités plus positives, TP↑/FN↓) plutôt qu'une dégradation du classement (AUC, métrique indépendante du seuil, en hausse), et la précision macro calibrée progresse. Vigilance issue de [8][9] : une tâche durcie par l'augmentation converge plus lentement — la courbe validation montait encore à l'ep. 15, d'où l'inscription d'une passe longue séparée (20-25 époques) au plan (§II.1, séquence). En conséquence : les changements d'EXP-CV-05 sont conservés (branche `feat/cv-augmentations-exp05`, tag `v1.1-cv-augmentations-exp05`) et les expériences suivantes comparent à EXP-CV-05.

### EXP-CV-06 — DINOv2 ViT-B/14 gelé, phase A, ASL + augmentations (09/12/2026)

- **Question / hypothèse :** des features auto-supervisées génériques (DINOv2, ViT-B/14, 768D) suffisent-elles, en linear probe, à approcher ConvNeXt-Base fine-tunée sur les pochettes metal ? Si le gelé approche EXP-CV-05, la difficulté vient de la tâche/données ; s'il est très en dessous, le fine-tuning domaine-spécifique est le facteur clé [3,4].
- **Variable modifiée (une seule, paquet « backbone phase A ») :** backbone `facebook/dinov2-base` **gelé sur tout le run** (nouveau script `src/train_dinov2.py`, support `dinov2-base` ajouté dans `src/models.py`) vs ConvNeXt-Base d'EXP-CV-05 (supervisée ImageNet, dégel complet époques 4-15). La tête est inchangée (Dropout/Linear 512/GELU/Dropout/Linear 23, entrée adaptée 768D au lieu de 1024D). Le gel intégral fait partie du design phase A du plan ; l'effet du dégel DINOv2 relèvera d'une phase B séparée si la phase A est compétitive.
- **Protocole figé avant run :** même split (`random_state=42`), mêmes pipelines EXP-CV-05 (augmentations train uniquement, val/test évaluation), ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, `num_workers` train 4 / val 2. Tête seule entraînée, LR 1e-4 constant (celui de la phase linear probing d'EXP-CV-05), 15 époques max, early stopping patience 3 sur AUC macro validation, meilleur modèle sauvegardé par AUC macro val dans `results/best_model_dinov2.pth`. Durée estimée : ~10-20 min (forward ViT gelé, pas de backward backbone).
- **Critères figés avant run :** **compétitif** (phase B et candidature ensemble autorisées) si AUC macro test >= 0,70 ; **concluant au sens remplacement de la référence** si AUC macro test >= 0,760 (0,755 + 0,005) **et** F1 micro calibré >= 0,348 (chute max 0,01 vs EXP-CV-05). **Intermédiaire** (0,70 <= macro < 0,760) : phase B/ensemble ou revert — à trancher. **Non concluant** (macro < 0,70) : revert du code DINOv2 (retour à la configuration EXP-CV-05, la plus fonctionnelle), restauration des artefacts EXP-CV-05 dans `results/` depuis `archives/2026_12_09_results_augmentations/`, et passage automatique à la passe longue II.1bis.
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-06 | 0,847 | 0,717 | 0,720 | 0,314 | 0,319 | 0,196 | 0,214 |

- **Résultats :** entraînement arrêté par early stopping à l'époque 14 (patience 3) ; trajectoire AUC macro validation : ep.1 0,6494 → ep.8 0,7302 → meilleur ep.10-11 **0,7307**, puis plateau (ep.12 0,7294 / ep.13 0,7267 / ep.14 0,7299). Durée d'entraînement ~20 min (14 époques, ~70 s/époque + validation). **Test :** AUC micro 0,847 / macro **0,717** / weighted 0,720 ; F1 fixe micro 0,314 / macro 0,196 / weighted 0,329 / samples 0,317 ; F1 calibré micro 0,319 / macro 0,214 / weighted 0,379 / samples 0,322. Par genre (test, cf. `evaluate_dinov2.txt`) : AUC élevées malgré petit support — Viking 0,851 (n=13), Speed 0,816 (n=24), Pagan 0,807 (n=5) — mais F1 faibles (seuils instables sur petits supports : Nu, AUC 0,598, seuil calibré 0,32 → précision 0,007 pour un rappel 0,667, n=6). **Artefacts :** `archives/2026_12_09_results_dinov2/` — modèle (hash SHA-256 `3c72da7ab387…`), seuils calibrés, ROC, 4 matrices de confusion, barres, UMAP 2D/3D (PNG+HTML), logs train complet et filtré, `evaluate_dinov2.txt`, `umap_dinov2.txt`, `analyse_tp_fp_fn_exp05_vs_exp06.txt`.
- **Analyse TP/FP/FN (recalculée le 09/12/2026, même session, modèles et seuils archivés ; les comptes EXP-CV-05 recalculés diffèrent très légèrement de ceux consignés dans EXP-CV-05 — TP 1 291 vs 1 300 en fixe — variabilité d'inférence bf16 ; les deltas ci-dessous sont calculés dans la même session)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-05 (recalcul) | 1 291 | 4 516 | 381 | 18 169 | 0,222 | 0,772 | 0,345 | 0,143 | 0,436 | 0,202 |
  | Fixe 0,50 | EXP-CV-06 | 1 281 | 5 150 | 391 | 17 535 | 0,199 | 0,766 | 0,316 | 0,133 | 0,476 | 0,197 |
  | Calibré | EXP-CV-05 (recalcul) | 929 | 2 615 | 743 | 20 070 | 0,262 | 0,556 | 0,356 | 0,191 | 0,388 | 0,229 |
  | Calibré | EXP-CV-06 | 982 | 3 512 | 690 | 19 173 | 0,219 | 0,587 | 0,319 | 0,169 | 0,422 | 0,214 |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **non satisfait**. En fixe, TP −10 et FN +10 (léger recul de rappel), FP +634, précision micro 0,222 → 0,199. En calibré, TP +53 / FN −53 mais FP +897 (≈17× le gain TP), précision micro 0,262 → 0,219 et précision macro 0,191 → 0,169. Le seul gain est un gain de rappel macro (+0,041 fixe / +0,034 calibré) acheté en faux positifs — même profil qu'EXP-CV-05 vs EXP-CV-04, en plus marqué.
- **Verdict :** **intermédiaire au sens des critères figés avant run** — AUC macro test 0,717 ≥ 0,70 (compétitif : phase B/ensemble autorisées) mais < 0,760 requis pour remplacer la référence, et F1 micro calibré 0,319 < 0,348 (garde-fou non tenu). Les features génériques DINOv2 gelées sont donc substantielles (macro 0,717, devant les runs historiques BCE EXP-CV-02/03) mais le fine-tuning domaine-spécifique de ConvNeXt apporte **+0,038 AUC macro**. **Reste à trancher :** (i) phase B (dégel des derniers blocs DINOv2, niveau 2 déjà codé dans `src/models.py`), (ii) candidature ensemble EXP-CV-05 + DINOv2 gelé, ou (iii) abandon de la piste DINOv2 (revert du code, retour à la configuration EXP-CV-05) et passage à la passe longue II.1bis. `results/best_model.pth` (EXP-CV-05) n'a pas été écrasé.
- **Décision du 09/12/2026 : phase B retenue** (dégel DINOv2) — voir EXP-CV-07. Vérification confirmée dans le code : la tête de classification est bien notre tête personnalisée (`src/models.py:58-64`, entrée 768D pour DINOv2) branchée sur l'embedding DINOv2, aucune tête DINO/ImageNet conservée ; en phase A, seul le niveau 1 était dégelé (tête seule, backbone intégralement gelé).

### EXP-CV-07 — DINOv2 phase B : dégel du dernier bloc ViT, ASL + augmentations (09/12/2026)

- **Question / hypothèse :** le fine-tuning du dernier bloc du ViT DINOv2 (bloc 12/12) suffit-il à combler l'écart de la phase A gelée (AUC macro test 0,717) vers la référence ConvNeXt fine-tunée EXP-CV-05 (0,755) ? Hypothèse : l'adaptation domaine du dernier bloc (features de haut niveau) apporte l'essentiel du gain du full fine-tuning, à coût VRAM/temps contenu — les 11 premiers blocs gelés conservent les features génériques basses/moyennes.
- **Variable modifiée (une seule vs EXP-CV-06) :** dégel du dernier bloc de l'encodeur DINOv2 (`encoder.layer[-1]`, niveau 2 de `unfreeze_layers`, `src/models.py:119-123`) **dès le début du run**, en plus de la tête personnalisée — au lieu du backbone intégralement gelé de la phase A. Nouveau script `src/train_dinov2_phaseb.py` (dérivé de `src/train_dinov2.py`) ; tout le reste est identique à EXP-CV-06 : tête (`Dropout/Linear 768→512/GELU/Dropout/Linear 512→23`), ASL, LR 1e-4 constant appliqué aux paramètres dégelés (tête + bloc 12, pas de LR différencié — ce serait une seconde variable), batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16. Les blocs 1-11 et l'embedding de patchs restent gelés.
- **Protocole figé avant run :** même split (`random_state=42`), pipelines EXP-CV-05 (augmentations train uniquement), ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), 15 époques max, early stopping patience 3 sur AUC macro validation, meilleur modèle sauvegardé dans `results/best_model_dinov2_phaseb.pth` (ni EXP-CV-05 ni la phase A écrasés). Durée estimée : ~20-30 min (backward limité au bloc 12 + tête).
- **Critères figés avant run :** **concluant — remplacement de la référence** si AUC macro test >= 0,760 **et** F1 micro calibré >= 0,348 (mêmes seuils qu'EXP-CV-06). **Progrès exploitable** si 0,722 <= AUC macro test < 0,760 (gain >= +0,005 vs phase A gelée, sans égaler la référence) : candidature ensemble EXP-CV-05 + phase B ou abandon — à trancher. **Non concluant** si AUC macro test < 0,722 : le dégel du bloc 12 n'apporte rien vs le gelé — revert du code DINOv2 (retour à la configuration EXP-CV-05, la plus fonctionnelle), restauration des artefacts EXP-CV-05 dans `results/` depuis `archives/2026_12_09_results_augmentations/`, passage automatique à la passe longue II.1bis. Dans tous les cas, verdict également lu au critère TP/FP/précision micro (cf. EXP-CV-05/06).
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-07 | 0,877 | 0,784 | 0,780 | 0,355 | 0,373 | 0,217 | 0,256 |

- **Résultats :** entraînement arrêté par early stopping à l'époque 6 (patience 3) ; trajectoire AUC macro validation : ep.1 0,7610 → ep.2 0,7878 → **meilleur ep.3 0,7928**, puis ep.4 0,7826 / ep.5 0,7899 / ep.6 0,7699 (perte validation en hausse dès ep.4 : surapprentissage rapide du bloc dégelé à LR constant). Durée ~8 min (6 époques, ~65 s/époque train + validation). **Test :** AUC micro 0,877 / macro **0,784** / weighted 0,780 ; F1 fixe micro 0,355 / macro 0,217 / weighted 0,369 / samples 0,368 ; F1 calibré micro 0,373 / macro 0,256 / weighted 0,424 / samples 0,385. Par genre (test, cf. `evaluate_dinov2_phaseb.txt`) : AUC fortes sur genres moyens (Post 0,895 n=10 mais F1 0,000 — toutes les probabilités sous le seuil calibré 0,52, problème de calibration pas de classement ; Deathcore 0,894, Viking 0,869, Power 0,862) ; points faibles : Avant-Garde AUC 0,639 F1 0,000 aux deux modes, Nu toujours inondé en calibré (seuil 0,34, précision 0,010, n=6). **Artefacts :** `archives/2026_12_09_results_dinov2_phaseb/` — modèle (hash SHA-256 `013554104d58…`), seuils calibrés, ROC, 4 matrices de confusion, barres, UMAP 2D/3D (PNG+HTML), logs train complet et filtré, `evaluate_dinov2_phaseb.txt`, `umap_dinov2_phaseb.txt`, `analyse_tp_fp_fn_exp05_exp06_exp07.txt`.
- **Analyse TP/FP/FN (recalculée le 09/12/2026, même session, modèles et seuils archivés ; comptes EXP-CV-05/06 strictement identiques au recalcul d'EXP-CV-06)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-05 (référence) | 1 291 | 4 516 | 381 | 18 169 | 0,222 | 0,772 | 0,345 | 0,143 | 0,436 | 0,202 |
  | Fixe 0,50 | EXP-CV-06 (gelé) | 1 281 | 5 150 | 391 | 17 535 | 0,199 | 0,766 | 0,316 | 0,133 | 0,476 | 0,197 |
  | Fixe 0,50 | EXP-CV-07 (phase B) | **1 327** | **4 434** | **345** | **18 251** | **0,230** | **0,794** | **0,357** | 0,142 | **0,498** | **0,218** |
  | Calibré | EXP-CV-05 (référence) | 929 | 2 615 | 743 | 20 070 | 0,262 | 0,556 | 0,356 | 0,191 | 0,388 | 0,229 |
  | Calibré | EXP-CV-06 (gelé) | 982 | 3 512 | 690 | 19 173 | 0,219 | 0,587 | 0,319 | 0,169 | 0,422 | 0,214 |
  | Calibré | EXP-CV-07 (phase B) | 900 | **2 278** | 772 | **20 407** | **0,283** | 0,538 | **0,371** | **0,234** | 0,378 | **0,256** |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » vs EXP-CV-05 : **satisfait en mode fixe** (TP +36, FP −82, FN −36, précision micro +0,008, rappel +0,022 ; précision macro inchangée −0,000) ; **satisfait sur précision/FP en mode calibré** (FP −337, précision micro +0,021, précision macro +0,043, F1 micro +0,015 / macro +0,028) au prix de TP −29 / FN +29 (seuils calibrés plus conservateurs). Vs phase A gelée (EXP-CV-06) : le dégel du bloc 12 réduit les FP de 716 (fixe) / 1 234 (calibré) avec F1 micro +0,041 / +0,053.
- **Verdict :** **concluant au sens des critères figés avant run** — AUC macro test 0,784 ≥ 0,760 requis **et** F1 micro calibré 0,373 ≥ 0,348 requis ; c'est la première configuration qui dépasse la référence EXP-CV-05 sur AUC macro (+0,029), AUC micro (+0,010), F1 macro calibré (+0,026 vs sortie evaluate EXP-CV-05) **et** au critère TP/FP/précision en mode fixe. L'adaptation du seul dernier bloc ViT apporte l'essentiel du gain (+0,067 AUC macro vs gelé) — le fine-tuning de features de haut niveau est le facteur différenciant, pas le backbone en soi. Si validée, EXP-CV-07 devient la référence (`results/best_model.pth` remplacé par le modèle phase B, commits EXP-CV-06 puis EXP-CV-07 sur la branche `feat/cv-dinov2-phaseb-exp07`, tag puis PR) ; sinon, les artefacts EXP-CV-05 restent la référence en place et la piste DINOv2 peut être écartée ou réservée à un ensemble. Vigilance : 1 run sans seed train fixé, mais écart large (+0,029 macro) loin du bruit inter-runs ; convergence très rapide (meilleur ep.3, perte val en hausse ensuite) — une passe longue n'a pas de sens sur cette configuration, un éventuel réglage viserait plutôt LR du bloc dégelé (expérience séparée).
- **Décision du 09/12/2026 : EXP-CV-07 devient la référence.** Commit sur `feat/cv-dinov2-phaseb-exp07` (commits EXP-CV-06 puis EXP-CV-07), tag `v1.2-cv-dinov2-phaseb-exp07` ; `results/best_model.pth` local remplacé par le modèle phase B (hash `013554104d58…`), seuils et figures de référence alignés depuis l'archive `archives/2026_12_09_results_dinov2_phaseb/`. Point d'attention consigné : `src/evaluate.py` et `src/umap_embeddings.py` gardent `architecture='convnext-base'` par défaut — évaluer la référence exige `architecture='dinov2-base'`. Suite immédiate : EXP-CV-08, dégel plus profond/complet de DINOv2 (voir entrée suivante).

### EXP-CV-08 — DINOv2 dégel complet (full fine-tuning), ASL + augmentations (09/12/2026)

- **Question / hypothèse :** après le gain du dégel du bloc 12 (EXP-CV-07, AUC macro test 0,784), le dégel de **tout** le ViT apporte-t-il un gain supplémentaire sur les pochettes metal, ou la convergence rapide/surapprentissage observés en phase B (meilleur ep.3) se soldent-ils par une dégradation ? Faisabilité matérielle vérifiée avant run : backward complet batch 32 (87,0 M paramètres entraînables) = **4,78 Go VRAM alloués / 5,17 Go réservés** sur les 8 Go de la RTX 5070 — le dégel complet tient, pas de repli nécessaire sur les 4 derniers blocs.
- **Variable modifiée (une seule vs EXP-CV-07) :** profondeur de dégel — **niveau 3 (tout le réseau)** dès le début du run, au lieu du seul bloc 12 (niveau 2). Nouveau script `src/train_dinov2_full.py` (dérivé de `src/train_dinov2_phaseb.py`) ; tout le reste est identique à EXP-CV-07 : tête personnalisée inchangée, ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), LR 1e-4 constant pour tous les paramètres (pas de LR différencié ni de warmup — ce seraient des variables supplémentaires ; l'early stopping sur AUC macro validation protège le checkpoint), batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, mêmes pipelines EXP-CV-05.
- **Protocole figé avant run :** même split (`random_state=42`), 15 époques max, early stopping patience 3 sur AUC macro validation, meilleur modèle sauvegardé dans `results/best_model_dinov2_full.pth` (la référence EXP-CV-07 `results/best_model.pth` n'est pas écrasée). Durée estimée : ~15-30 min selon l'époque d'arrêt (backward complet plus coûteux que la phase B).
- **Critères figés avant run :** **concluant — remplacement de la référence EXP-CV-07** si AUC macro test ≥ 0,789 (+0,005 vs 0,784) **et** F1 micro calibré ≥ 0,363 (chute max 0,01 vs 0,373). **Équivalence** si 0,774 ≤ AUC macro test < 0,789 : conserver EXP-CV-07, plus simple à entraîner, ou ensemble — à trancher. **Non concluant** si AUC macro test < 0,774 (chute > 0,010) : revert du script EXP-CV-08, retour à la configuration EXP-CV-07 (référence fonctionnelle), artefacts `results/` restaurés depuis `archives/2026_12_09_results_dinov2_phaseb/` ; l'échelon intermédiaire (4 derniers blocs dégelés) ne serait lancé que comme expérience séparée. Dans tous les cas, lecture TP/FP/précision micro jointe au verdict.
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-08 | 0,827 | 0,619 | 0,645 | 0,285 | 0,212 | 0,106 | 0,145 |

- **Résultats :** 15/15 époques sans early stopping (micro-améliorations val continues, patience jamais atteinte). Trajectoire AUC macro validation : ep.1 **0,5322** (effondrement immédiat des features pré-entraînées) → ep.5 0,5753 → ep.10 0,6040 → **meilleur ep.13 0,6213** ; perte train quasi plate (~0,038) dès ep.3 — le réseau réapprend lentement sans jamais retrouver le niveau gelé/phase B. Durée ~27 min (15 époques, ~105 s/époque). **Test :** AUC micro 0,827 / macro **0,619** / weighted 0,645 ; F1 fixe micro 0,285 / macro 0,106 ; F1 calibré micro 0,212 / macro 0,145 (cf. `evaluate_dinov2_full.txt` ; seuls Power 0,753 et Symphonic 0,716 gardent une AUC correcte, Nu 0,308 et Pagan 0,417 sous le hasard). **Artefacts :** `archives/2026_12_09_results_dinov2_full/` — modèle (hash SHA-256 `da7a61b67c97…`), seuils calibrés, ROC, 4 matrices, barres, logs train complet et filtré, `evaluate_dinov2_full.txt`, `analyse_tp_fp_fn_exp07_vs_exp08.txt` (pas d'UMAP : configuration écartée, cf. §II.7 « UMAP finalistes seulement »).
- **Analyse TP/FP/FN (même session que la référence, modèles/seuils archivés)** : fixe — TP 1 293, FP 6 072, FN 379, précision micro 0,176 (vs EXP-CV-07 : TP −34, FP **+1 638**, précision micro −0,055) ; calibré — TP 1 017, FP 6 972, FN 655, précision micro 0,127 (FP **+4 694**, précision micro −0,156). Critère TP/FP/précision : largement non satisfait dans les deux modes.
- **Verdict :** **non concluant au sens des critères figés avant run** — AUC macro test 0,619 < 0,774 requis (et < 0,717 de la phase A gelée : le dégel complet à LR 1e-4 constant **détruit** les features DINOv2 dès la première époque, 0,5322 val, puis ne s'en remet pas en 15 époques). **Revert appliqué** : script `src/train_dinov2_full.py` supprimé du dépôt, référence EXP-CV-07 inchangée (`results/best_model.pth` hash `013554104d58…`, figures restaurées depuis `archives/2026_12_09_results_dinov2_phaseb/`). Interprétation : à LR uniforme 1e-4, tout le ViT est trop instable pour ce dataset (~8 500 images train) — soit la profondeur dégelée est en cause, soit le LR commun (1e-4 adapté à la tête seule/bloc unique, trop élevé pour un FT complet de ViT, où 1e-5–3e-5 serait l'ordre de grandeur usuel). Les deux facteurs restent confondus dans cet échec ; EXP-CV-09 (4 derniers blocs, LR inchangé) isole la profondeur à LR constant, un éventuel réglage LR du backbone relèverait d'une expérience séparée.

### EXP-CV-09 — DINOv2 dégel des 4 derniers blocs, ASL + augmentations (09/12/2026)

- **Question / hypothèse :** le dégel complet ayant effondré les features (EXP-CV-08, val ep.1 0,5322), un dégel intermédiaire des **4 derniers blocs** (9–12) apporte-t-il un gain sur le bloc unique (EXP-CV-07, macro test 0,784) sans détruire les blocs bas/moyens gelés ? C'est le repli « plus profond » prévu après l'échec du complet. Vigilance : si l'effondrement d'EXP-CV-08 vient du LR 1e-4 plutôt que de la profondeur, EXP-CV-09 peut aussi régresser — l'ép. 1 en validation servira de signal immédiat.
- **Variable modifiée (une seule vs EXP-CV-07) :** profondeur de dégel — **blocs 9, 10, 11, 12** dégelés dès le début, au lieu du seul bloc 12. Helper `unfreeze_last_n_blocks(..., n_blocks=4)` ajouté dans `src/models.py` ; nouveau script `src/train_dinov2_4blocks.py`. Tout le reste identique à EXP-CV-07 : tête personnalisée, ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), LR 1e-4 constant commun (pas de LR différencié — ce serait une seconde variable, expérience séparée si celle-ci échoue), batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, pipelines EXP-CV-05.
- **Protocole figé avant run :** même split (`random_state=42`), 15 époques max, early stopping patience 3 sur AUC macro validation, meilleur modèle dans `results/best_model_dinov2_4blocks.pth` (référence EXP-CV-07 non écrasée). Durée estimée ~15-25 min.
- **Critères figés avant run (mêmes seuils qu'EXP-CV-08, vs référence EXP-CV-07) :** **concluant** si AUC macro test ≥ 0,789 **et** F1 micro calibré ≥ 0,363. **Équivalence** si 0,774 ≤ macro < 0,789. **Non concluant** si macro < 0,774 : revert du script EXP-CV-09 (retour config EXP-CV-07), artefacts `results/` restaurés depuis `archives/2026_12_09_results_dinov2_phaseb/` ; la piste suivante serait alors un réglage LR du backbone (expérience séparée), pas un dégel plus profond. Lecture TP/FP/précision jointe dans tous les cas.
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-09 | 0,874 | 0,797 | 0,789 | 0,353 | 0,383 | 0,232 | 0,278 |

- **Résultats :** entraînement arrêté par early stopping à l'époque 10 ; trajectoire AUC macro validation : ep.1 0,7097 (pas d'effondrement — les blocs bas gelés stabilisent, contrairement au dégel complet d'EXP-CV-08 à 0,5322) → ep.3 0,7886 → **meilleur ep.7 0,7912**, puis plateau ep.4-8 (~0,787-0,791) et déclin ep.9-10 (0,7843 / 0,7734). Durée ~15 min de temps actif (10 époques, pause utilisateur au milieu sans effet sur le run). **Test :** AUC micro 0,874 / macro **0,797** / weighted 0,789 ; F1 fixe micro 0,353 / macro 0,232 / weighted 0,389 / samples 0,370 ; F1 calibré micro **0,383** / macro **0,278** / weighted 0,436 / samples 0,402 (cf. `evaluate_dinov2_4blocks.txt`). Par genre : AUC élevées et homogènes (Deathcore 0,885, Viking 0,873, Power 0,864, Pagan 0,850, Speed 0,849, Post 0,835) ; Avant-Garde reste le point faible en F1 (AUC 0,736 mais F1 0,025 en calibré, seuil 0,52, précision 0,015) et Industrial F1 fixe 0,000. **Artefacts :** `archives/2026_12_09_results_dinov2_4blocks/` — modèle (hash SHA-256 `d3bb73e7ee9d…`), seuils calibrés, ROC, 4 matrices, barres, UMAP 2D/3D (PNG+HTML), logs train complet et filtré, `evaluate_dinov2_4blocks.txt`, `umap_dinov2_4blocks.txt`, `analyse_tp_fp_fn_exp07_vs_exp09.txt`.
- **Analyse TP/FP/FN (même session, modèles/seuils archivés ; comptes EXP-CV-07 identiques au recalcul d'EXP-CV-08)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-07 (référence) | 1 327 | 4 434 | 345 | 18 251 | 0,230 | 0,794 | 0,357 | 0,142 | 0,498 | 0,218 |
  | Fixe 0,50 | EXP-CV-09 (4 blocs) | 1 285 | **4 291** | 387 | **18 394** | 0,230 | 0,769 | 0,355 | **0,154** | **0,525** | **0,233** |
  | Calibré | EXP-CV-07 (référence) | 900 | 2 278 | 772 | 20 407 | 0,283 | 0,538 | 0,371 | 0,234 | 0,378 | 0,256 |
  | Calibré | EXP-CV-09 (4 blocs) | **951** | 2 375 | **721** | 20 310 | **0,286** | **0,569** | **0,381** | 0,230 | **0,415** | **0,276** |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **partiellement satisfaite, honnêtement mitigée**. En fixe : FP −143 et précision macro +0,012, mais TP −42 / FN +42 et précision micro plate (0,230 → 0,230) — le modèle est plus conservateur sur les fréquents, meilleur sur les rares (rappel macro +0,027). En calibré : TP +51 / FN −51, précision micro +0,003, F1 micro +0,009 et macro +0,020, au prix de FP +97 (seuils propres à chaque run, à lire avec prudence). Le gain net est un gain de classement (AUC macro +0,013) et de F1 macro, pas un gain uniforme TP/FP en fixe.
- **Verdict :** **concluant au sens des critères figés avant run** — AUC macro test 0,797 ≥ 0,789 requis **et** F1 micro calibré 0,383 ≥ 0,363 requis (marge +0,020) ; F1 macro calibré 0,278 vs 0,256 en EXP-CV-07, AUC weighted 0,789 vs 0,780. Le dégel intermédiaire (4 blocs) fonctionne là où le complet s'effondrait : la profondeur dégelée modérée à LR 1e-4 est viable, le palier se situe entre 1 et 4 blocs (gain macro +0,013 vs bloc unique, val quasi égale 0,7912 vs 0,7928 — l'essentiel du gain test vient des genres rares). Si validée, EXP-CV-09 devient la référence (`results/best_model.pth` remplacé, commits sur `feat/cv-dinov2-4blocks-exp09`, tag puis PR) ; sinon la configuration EXP-CV-07 reste la référence en place. Vigilances : 1 run sans seed train (écart macro +0,013, au-dessus du bruit usuel mais pas massif) ; AUC micro fixe quasi inchangée (0,874 vs 0,877). Piste LR backbone (EXP-CV-08 à 1e-5–3e-5) non entamée : elle reste une expérience séparée possible ensuite, de même que l'ensemble EXP-CV-07 + EXP-CV-09.
- **Décision du 09/12/2026 : EXP-CV-09 devient la référence.** Commit sur `feat/cv-dinov2-4blocks-exp09`, tag `v1.3-cv-dinov2-4blocks-exp09` ; `results/best_model.pth` local remplacé par le modèle 4 blocs (hash `d3bb73e7ee9d…`), seuils et figures de référence alignés depuis l'archive `archives/2026_12_09_results_dinov2_4blocks/`. Réserve consignée au verdict (gain TP/FP fixe mitigé, écart macro +0,013 sur 1 run) acceptée. Point d'attention inchangé : `src/evaluate.py` et `src/umap_embeddings.py` gardent `architecture='convnext-base'` par défaut — évaluer la référence exige `architecture='dinov2-base'`.

### EXP-CV-10 — Réglage ASL fin : `gamma_pos` 1,0 → 0 sur la référence EXP-CV-09 (09/12/2026)

- **Question / hypothèse :** notre `gamma_pos=1,0` s'écarte du papier Ridnik et al. [2] (`γ+=0`, `γ−=4`, `m=0,05` sur leurs benchmarks principaux — cf. note EXP-CV-04). Aligner `gamma_pos` sur 0 (positifs non focalisés, perte = −log p standard côté positifs) améliore-t-il les genres rares sans dégrader les fréquents, sur la configuration de référence actuelle (DINOv2 4 blocs) ? Première des 2-3 variantes maximales du §II.4, un dernier réglage ASL à la fois.
- **Variable modifiée (une seule vs EXP-CV-09) :** `gamma_pos` de l'AsymmetricLoss **1,0 → 0,0** (`gamma_neg=4,0` et `clip=0,05` inchangés). Nouveau script `src/train_dinov2_gammapos0.py` (dérivé de `src/train_dinov2_4blocks.py`) ; tout le reste identique à EXP-CV-09 : DINOv2 ViT-B/14, blocs 9-12 + tête dégelés dès le début, LR 1e-4 constant, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, pipelines EXP-CV-05, 15 époques max, patience 3.
- **Protocole figé avant run :** même split (`random_state=42`), meilleur modèle sauvegardé dans `results/best_model_dinov2_gammapos0.pth` (référence EXP-CV-09 `results/best_model.pth` non écrasée). Durée estimée ~15 min (référence EXP-CV-09 : ~15 min actif, 10 époques).
- **Critères figés avant run :** **concluant — remplacement de la référence EXP-CV-09** si AUC macro test ≥ 0,802 (0,797 + 0,005) **et** F1 micro calibré ≥ 0,373 (chute max 0,01 vs 0,383). **Équivalence** si 0,787 ≤ AUC macro test < 0,802 (à ±0,01 de la référence) : conserver EXP-CV-09 ou ce réglage — à trancher. **Non concluant** si AUC macro test < 0,787 : revert du script EXP-CV-10, retour à la configuration EXP-CV-09 (référence fonctionnelle), artefacts `results/` restaurés depuis `archives/2026_12_09_results_dinov2_4blocks/` ; la seconde variante II.4 (`gamma_neg` 4 → 2 ou 6) ne serait lancée que comme expérience séparée. Lecture TP/FP/précision jointe dans tous les cas.
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-10 | 0,880 | 0,789 | 0,786 | 0,303 | 0,384 | 0,199 | 0,256 |

- **Résultats :** entraînement arrêté par early stopping à l'époque 9 ; trajectoire AUC macro validation : ep.1 0,7226 → ep.3 0,7767 → **meilleur ep.6 0,7870** (contre 0,7912 en EXP-CV-09), puis reflux ep.7-9 (0,7740 / 0,7716 / 0,7774). **Test :** AUC micro 0,880 / macro **0,789** / weighted 0,786 ; F1 fixe micro 0,303 / macro 0,199 / weighted 0,337 / samples 0,323 ; F1 calibré micro 0,384 / macro 0,256 / weighted 0,433 / samples 0,401 (cf. `evaluate_dinov2_gammapos0.txt`). **Artefacts :** `archives/2026_12_09_results_dinov2_gammapos0/` — modèle (hash SHA-256 `972dfd3b32de…`), seuils calibrés, ROC, 4 matrices, barres, logs train complet et filtré, `evaluate_dinov2_gammapos0.txt`, `analyse_tp_fp_fn_exp09_vs_exp10.txt` (pas d'UMAP : résultat non concluant en remplacement, cf. verdict).
- **Analyse TP/FP/FN (même session, modèles/seuils archivés)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-09 (référence) | 1 285 | 4 291 | 387 | 18 394 | 0,230 | 0,769 | 0,355 | 0,154 | 0,525 | 0,233 |
  | Fixe 0,50 | EXP-CV-10 (`gamma_pos=0`) | 1 441 | **6 361** | 231 | 16 324 | **0,185** | 0,862 | 0,304 | 0,126 | 0,569 | 0,201 |
  | Calibré | EXP-CV-09 (référence) | 951 | 2 375 | 721 | 20 310 | 0,286 | 0,569 | 0,381 | 0,230 | 0,415 | 0,276 |
  | Calibré | EXP-CV-10 (`gamma_pos=0`) | 960 | 2 380 | 712 | 20 305 | 0,287 | 0,574 | 0,383 | 0,229 | 0,402 | 0,255 |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **non satisfaisante**. En fixe, `gamma_pos=0` relève les probabilités positives (TP +156 mais FP +2 070, précision micro −0,046, F1 micro −0,050) : le point de fonctionnement fixe explose en faux positifs. En calibré, les comptes sont quasi identiques (TP +9, FP +5, précision micro +0,001) mais le F1 macro recule (−0,021) : le classement des genres rares ne s'améliore pas.
- **Verdict :** **équivalence au sens des critères figés avant run, non remplacement** — AUC macro test 0,789 ∈ [0,787 ; 0,802) requis pour l'équivalence, et < 0,802 requis pour le remplacement ; F1 micro calibré 0,384 ≥ 0,373 seul ne suffit pas (condition conjointe non remplie). Ni le critère strict TP/FP ni le F1 macro ne plaident pour `gamma_pos=0` sur ce dataset : la valeur 1,0 de la référence EXP-CV-09 est au moins aussi bonne, et nettement meilleure à seuil fixe. **Reste à trancher :** conserver EXP-CV-09 comme référence et écarter ce réglage (revert du script, artefacts `results/` déjà restaurés depuis l'archive EXP-CV-09 — figures vérifiées identiques), ou valider EXP-CV-10 malgré l'équivalence (alignement papier [2]). La seconde variante II.4 (`gamma_neg` 4 → 2 ou 6) resterait une expérience séparée.
- **Décision du 09/12/2026 : EXP-CV-09 conservée comme référence, `gamma_pos=0` écarté.** Script `src/train_dinov2_gammapos0.py` supprimé (revert), branche EXP-CV-10 supprimée après report de cette entrée sur la branche de référence ; artefacts EXP-CV-10 conservés uniquement dans `archives/2026_12_09_results_dinov2_gammapos0/`. Pas de nouveau tag : la référence fonctionnelle reste EXP-CV-09 (4 blocs, `gamma_pos=1,0`, tag `v1.3-cv-dinov2-4blocks-exp09`), `results/best_model.pth` inchangé.

### EXP-CV-11 — Réglage ASL fin (suite II.4) : `gamma_neg` 4,0 → 2,0 sur la référence EXP-CV-09 (09/12/2026)

- **Question / hypothèse :** après l'échec relatif d'EXP-CV-10 (`gamma_pos=0` : équivalence macro mais FP fixes +2 070), tester l'autre curseur du §II.4 : `gamma_neg` 4,0 → 2,0. Baisser `gamma_neg` réduit la focalisation qui écrase les négatifs faciles ; le gradient négatif relatif remonte, ce qui devrait rendre le modèle plus conservateur (précision micro en hausse, FP en baisse — le point faible actuel : précision micro fixe 0,230 en EXP-CV-09), au prix possible d'un rappel en baisse. Seconde et dernière variante ASL du budget II.4 (2-3 runs max).
- **Variable modifiée (une seule vs EXP-CV-09) :** `gamma_neg` de l'AsymmetricLoss **4,0 → 2,0** (`gamma_pos=1,0` et `clip=0,05` inchangés — retour au `gamma_pos` de référence après EXP-CV-10). Nouveau script `src/train_dinov2_gammaneg2.py` (dérivé de `src/train_dinov2_4blocks.py`) ; tout le reste identique à EXP-CV-09 : DINOv2 ViT-B/14, blocs 9-12 + tête dégelés dès le début, LR 1e-4 constant, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, pipelines EXP-CV-05, 15 époques max, patience 3.
- **Protocole figé avant run :** même split (`random_state=42`), meilleur modèle sauvegardé dans `results/best_model_dinov2_gammaneg2.pth` (référence EXP-CV-09 `results/best_model.pth` non écrasée). Durée estimée ~15 min (référence EXP-CV-09 : ~15 min actif, 10 époques ; EXP-CV-10 : 9 époques).
- **Critères figés avant run :** **concluant — remplacement de la référence EXP-CV-09** si AUC macro test ≥ 0,802 (0,797 + 0,005) **et** F1 micro calibré ≥ 0,373 (chute max 0,01 vs 0,383). **Équivalence** si 0,787 ≤ AUC macro test < 0,802. **Non concluant** si AUC macro test < 0,787 : revert du script EXP-CV-11, retour à la configuration EXP-CV-09 (référence fonctionnelle), artefacts `results/` restaurés depuis `archives/2026_12_09_results_dinov2_4blocks/`. Lecture TP/FP/précision jointe dans tous les cas ; la variante `gamma_neg=6` ne serait lancée que comme expérience séparée (elle va à l'encontre de l'hypothèse précision ci-dessus).
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-11 | 0,877 | 0,785 | 0,778 | 0,438 | 0,356 | 0,153 | 0,253 |

- **Résultats :** entraînement arrêté par early stopping à l'époque 7 ; trajectoire AUC macro validation : ep.1 0,7303 → ep.2 0,7785 → **meilleur ep.4 0,7902** (proche des 0,7912 d'EXP-CV-09), puis reflux ep.5-7 (0,7792 / 0,7796 / 0,7846). **Test :** AUC micro 0,877 / macro **0,785** / weighted 0,778 ; F1 fixe micro 0,438 / macro 0,153 / weighted 0,376 / samples 0,421 ; F1 calibré micro 0,356 / macro 0,253 / weighted 0,425 / samples 0,376 (cf. `evaluate_dinov2_gammaneg2.txt`). À seuil fixe, 11 genres sur 23 ont un F1 de 0,000 (aucune probabilité ≥ 0,50 : Avant-Garde, Folk, Grindcore, Groove, Industrial, Metalcore, Nu, Pagan, Post, Speed, Stoner, Symphonic, Viking) — le modèle est devenu très conservateur. **Artefacts :** `archives/2026_12_09_results_dinov2_gammaneg2/` — modèle (hash SHA-256 `7fda674caa49…`), seuils calibrés, ROC, 4 matrices, barres, logs train complet et filtré, `evaluate_dinov2_gammaneg2.txt`, `analyse_tp_fp_fn_exp09_vs_exp11.txt` (pas d'UMAP : écartée).
- **Analyse TP/FP/FN (même session, modèles/seuils archivés)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-09 (référence) | 1 285 | 4 291 | 387 | 18 394 | 0,230 | 0,769 | 0,355 | 0,154 | 0,525 | 0,233 |
  | Fixe 0,50 | EXP-CV-11 (`gamma_neg=2`) | 700 | **839** | 972 | 21 846 | **0,455** | 0,419 | **0,436** | 0,193 | 0,156 | 0,153 |
  | Calibré | EXP-CV-09 (référence) | 951 | 2 375 | 721 | 20 310 | 0,286 | 0,569 | 0,381 | 0,230 | 0,415 | 0,276 |
  | Calibré | EXP-CV-11 (`gamma_neg=2`) | 965 | 2 777 | 707 | 19 908 | 0,258 | 0,577 | 0,356 | 0,237 | 0,420 | 0,254 |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **l'hypothèse précision est mécaniquement confirmée mais au prix du rappel, et elle ne survit pas à la calibration**. En fixe : FP −3 452 et précision micro doublée (0,230 → 0,455), F1 micro +0,081, mais TP −585 / FN +585 et rappel macro −0,369 (F1 macro fixe −0,080) — simple déplacement du point de fonctionnement vers le bas, les genres rares disparaissent à seuil 0,50. En calibré (seuils val propres) : TP +14 seulement, FP +402, précision micro −0,028, F1 micro −0,024 et macro −0,022.
- **Verdict :** **non concluant au sens des critères figés avant run** — AUC macro test 0,785 < 0,787 (borne basse de l'équivalence, marge 0,002) **et** F1 micro calibré 0,356 < 0,373 (garde-fou non tenu) ; le critère de remplacement (≥ 0,802) est loin. **Revert automatique appliqué** selon le protocole figé : script `src/train_dinov2_gammaneg2.py` supprimé, branche EXP-CV-11 supprimée après report de cette entrée sur la branche de référence, artefacts `results/` restaurés depuis `archives/2026_12_09_results_dinov2_4blocks/` (modèle de référence `results/best_model.pth` inchangé, hash `d3bb73e7ee9d…`). Conclusion II.4 : les deux curseurs ASL testés (`gamma_pos=0` EXP-CV-10, `gamma_neg=2` EXP-CV-11) dégradent le couple référence par déplacements opposés du point de fonctionnement (FP fixes +2 070 dans un cas, rappel fixe effondré dans l'autre) ; le réglage de référence (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`) reste le meilleur des trois. La direction `gamma_neg=6` (opposée) n'est pas entamée : elle augmenterait encore les probabilités positives, dans le sens déjà sanctionné en EXP-CV-10 à seuil fixe.

### EXP-CV-12 — Ensemble EXP-CV-07 + EXP-CV-09 (moyenne de probabilités, §II.6) (09/12/2026)

- **Question / hypothèse :** les deux références DINOv2 dégelées (EXP-CV-07, bloc 12, macro test 0,784 ; EXP-CV-09, 4 blocs, macro test 0,797) ont des profondeurs de dégel différentes et leurs erreurs sont partiellement décorrélées. Une moyenne simple de leurs probabilités peut-elle dépasser la meilleure des deux (gain classique d'ensemble [cf. §II.6], sans aucun entraînement) ?
- **Variable modifiée (une seule vs EXP-CV-09) :** inférence — probabilité ensemble = moyenne arithmétique 0,5/0,5 des probabilités sigmoid d'EXP-CV-07 et d'EXP-CV-09 (même architecture `dinov2-base`, même pipeline d'évaluation, AMP bfloat16 comme les analyses précédentes). Aucun poids modifié, aucun entraînement. Seuils calibrés sur la validation avec la fonction existante de `src/evaluate.py` (`find_best_thresholds_per_class`, grille 0,10-0,80 pas 0,02, `min_positives=3`, défaut 0,50) appliquée aux probabilités d'ensemble validation — protocole de calibration inchangé. Nouveau script `src/ensemble_dinov2.py` ; les deux checkpoints sont lus depuis leurs archives (`archives/2026_12_09_results_dinov2_phaseb/best_model_dinov2_phaseb.pth`, `archives/2026_12_09_results_dinov2_4blocks/best_model_dinov2_4blocks.pth`), `results/` non modifié pendant le run.
- **Protocole figé avant run :** même split (`random_state=42`) via `get_dataloaders` ; métriques test complètes (AUC micro/macro/weighted, F1 fixe + calibré micro/macro/weighted/samples, TP/FP/FN/P/R fixe et calibré) pour l'ensemble **et** pour chaque membre seul dans la même session (comparaison à session constante). Sorties : rapport texte, seuils d'ensemble JSON, probabilités test/val NPZ dans l'archive. Durée estimée ~10 min (2 × 2 inférences val+test).
- **Critères figés avant run :** **concluant — remplacement de la référence EXP-CV-09 par l'ensemble** si AUC macro test ≥ 0,802 (0,797 + 0,005) **et** F1 micro calibré ≥ 0,373. La référence deviendrait alors un ensemble de 2 checkpoints + seuils propres, le script `src/ensemble_dinov2.py` étant conservé comme méthode d'inférence de référence. **Équivalence** si 0,787 ≤ AUC macro test < 0,802. **Non concluant** si AUC macro test < 0,787 : script supprimé, aucun artefact de référence produit, retour à EXP-CV-09 inchangée. Lecture TP/FP/précision jointe dans tous les cas, y compris vs chaque membre.
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-12 | 0,889 | 0,813 | 0,804 | 0,372 | 0,405 | 0,242 | 0,305 |

- **Résultats :** inférence seule (~3 min, 4 passages val+test). **Ensemble test :** AUC micro 0,889 / macro **0,813** / weighted 0,804 ; F1 fixe micro 0,372 / macro 0,242 / weighted 0,388 / samples 0,388 ; F1 calibré micro **0,405** / macro **0,305** / weighted 0,458 / samples 0,418 (cf. `ensemble_report.txt`). L'ensemble dépasse **les deux membres sur les trois AUC et sur tous les F1**, en fixe comme en calibré. AUC par genre élevées et homogènes (Viking 0,911, Deathcore 0,902, Post 0,882, Power 0,878, Industrial 0,869, Speed 0,859, Pagan 0,856 ; point faible persistant Avant-Garde 0,715). **Artefacts :** `archives/2026_12_09_results_dinov2_ensemble/` — `ensemble_report.txt` (métriques ensemble + membres même session, AUC par genre), `best_thresholds_ensemble.json` (seuils calibrés sur l'ensemble), `probs_ensemble.npz` (probabilités val/test + cibles + seuils), log de run. Aucun nouveau `.pth` : la référence-ensemble serait les deux checkpoints archivés + ces seuils, inférés par `src/ensemble_dinov2.py`.
- **Analyse TP/FP/FN (même session, membres seuls recalculés à l'identique des archives)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-07 (bloc 12) | 1 327 | 4 434 | 345 | 18 251 | 0,230 | 0,794 | 0,357 | 0,142 | 0,498 | 0,218 |
  | Fixe 0,50 | EXP-CV-09 (4 blocs, référence) | 1 285 | 4 291 | 387 | 18 394 | 0,230 | 0,769 | 0,355 | 0,154 | 0,525 | 0,233 |
  | Fixe 0,50 | **Ensemble 07+09** | **1 329** | **4 138** | **343** | **18 547** | **0,243** | **0,795** | **0,372** | 0,165 | 0,511 | 0,242 |
  | Calibré | EXP-CV-07 (bloc 12) | 900 | 2 278 | 772 | 20 407 | 0,283 | 0,538 | 0,371 | 0,234 | 0,378 | 0,256 |
  | Calibré | EXP-CV-09 (4 blocs, référence) | 951 | 2 375 | 721 | 20 310 | 0,286 | 0,569 | 0,381 | 0,230 | 0,415 | 0,276 |
  | Calibré | **Ensemble 07+09** | **1 003** | **2 283** | **669** | 20 402 | **0,305** | **0,600** | **0,405** | 0,274 | 0,437 | 0,305 |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **pleinement satisfaite**. Vs EXP-CV-09, en fixe : TP +44, FP −153, FN −44, précision micro +0,013 (0,230 → 0,243) ; en calibré : TP +52, FP −92, FN −52, précision micro +0,019 (0,286 → 0,305), précision macro +0,044. Vs EXP-CV-07, même sens en fixe (TP +2, FP −296) et en calibré (TP +103, FN −103, FP +5 quasi stable).
- **Verdict :** **concluant au sens des critères figés avant run** — AUC macro test 0,813 ≥ 0,802 requis (marge +0,011 au-dessus du seuil, +0,016 vs la référence EXP-CV-09) **et** F1 micro calibré 0,405 ≥ 0,373 requis ; F1 macro calibré 0,305 vs 0,276 (référence) et 0,256 (EXP-CV-07), AUC weighted 0,804 vs 0,789/0,780. Contrairement aux déplacements de point de fonctionnement d'EXP-CV-10/11, le gain est un vrai gain de classement (les trois AUC dépassent les deux membres) **et** de comptes au seuil fixe. Limites : les poids 0,5/0,5 n'ont pas été optimisés (un pondéré pourrait faire mieux ou moins bien — ce serait une variable séparée) ; l'ensemble double le coût d'inférence (2 checkpoints) ; pas d'UMAP d'ensemble (les embeddings restent ceux des membres). Si validé, la référence devient l'ensemble EXP-CV-07+EXP-CV-09 (script conservé, commits sur `feat/cv-ensemble-exp12`, tag) ; sinon la configuration EXP-CV-09 seule reste la référence en place.
- **Décision du 09/12/2026 : l'ensemble EXP-CV-07+EXP-CV-09 devient la référence.** Commit sur `feat/cv-ensemble-exp12`, tag `v1.4-cv-ensemble-exp12` ; `src/ensemble_dinov2.py` conservé comme méthode d'inférence de référence (les deux checkpoints archivés restent inchangés, `results/best_model.pth` local reste le membre EXP-CV-09). Stratégie d'extension consignée : un futur membre n'a **pas** à dépasser individuellement la référence — il doit être compétent (macro test au moins ~0,70, au-dessus du seuil de compétitivité déjà utilisé en II.2) **et complémentaire** (erreurs décorrélées : autre profondeur de dégel, autre backbone, autre loss/réglage, autre graine/augmentation). Chaque candidat passera deux filtres figés avant run : (1) performance propre vs le meilleur modèle unique, (2) **valeur ajoutée dans l'ensemble** — l'ensemble élargi (moyenne simple) doit dépasser l'ensemble courant aux mêmes critères (macro ≥ référence + 0,005 et F1 micro calibré sans chute > 0,01) ; les membres écartés seuls mais archivés (EXP-CV-10/11 par exemple) peuvent être retestés en ajout d'ensemble à coût d'inférence seul, comme expérience séparée.

### EXP-CV-13 — Ajout d'EXP-CV-05 (ConvNeXt) à l'ensemble de référence EXP-CV-12 (§II.6, extension) (09/12/2026)

- **Question / hypothèse :** protocole d'extension décidé le 09/12/2026 (voir décision EXP-CV-12) : un membre n'a pas à battre la référence, il doit être compétent **et décorrélé**. EXP-CV-05 (ConvNeXt-Base fine-tunée, ASL + augmentations, macro test 0,755 — au-dessus du seuil de compétitivité ~0,70) est le candidat archivé le plus différent des deux membres DINOv2 (autre paradigme de pré-entraînement supervisé ImageNet, autre architecture ConvNet vs ViT). Sa valeur ajoutée dans la moyenne élargie est testée à coût d'inférence seul, avant tout nouvel entraînement.
- **Variable modifiée (une seule vs la référence EXP-CV-12) :** inférence — probabilité ensemble = moyenne arithmétique **1/3 chacun** des probabilités sigmoid d'EXP-CV-07, EXP-CV-09 et EXP-CV-05 (`archives/2026_12_09_results_augmentations/best_model.pth`, architecture `convnext-base`, hash `3ed666c76fe2…`). Aucun poids modifié, aucun entraînement ; seuils recalibrés sur la validation par l'ensemble élargi avec `find_best_thresholds_per_class` (`src/evaluate.py`, protocole inchangé). Nouveau script `src/ensemble_3models.py` (dérivé de `src/ensemble_dinov2.py`, architecture par membre) ; `results/` non modifié pendant le run. Les métriques des **trois membres seuls** et de **l'ensemble à 2** (référence EXP-CV-12 recalculée) sont rapportées dans la même session.
- **Protocole figé avant run :** même split (`random_state=42`), AMP bfloat16, pipelines d'évaluation inchangées ; sorties : rapport texte complet (AUC, F1 fixe/calibré, TP/FP/FN des 3 membres + ensemble à 2 + ensemble à 3), seuils à 3 JSON, probabilités val/test NPZ dans l'archive. Durée estimée ~5 min (3 modèles × val+test).
- **Critères figés avant run (« filtre 2 » de la décision EXP-CV-12, appliqués à l'ensemble élargi vs référence EXP-CV-12 : macro 0,813, F1 micro cal. 0,405) :** **concluant — l'ensemble devient la référence à 3 membres** si AUC macro test ≥ 0,818 (0,813 + 0,005) **et** F1 micro calibré ≥ 0,395 (chute max 0,01). **Équivalence** si 0,803 ≤ AUC macro test < 0,818. **Non concluant** si AUC macro test < 0,803 : script supprimé, référence EXP-CV-12 inchangée. Lecture TP/FP/précision jointe dans tous les cas, vs ensemble à 2 et vs chaque membre.
**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-13 | 0,891 | 0,814 | 0,805 | 0,376 | 0,382 | 0,242 | 0,287 |

- **Résultats :** inférence seule (~5 min, 3 modèles × val+test). **Ensemble à 3 test :** AUC micro 0,891 / macro **0,814** / weighted 0,805 ; F1 fixe micro 0,376 / macro 0,242 / weighted 0,385 / samples 0,389 ; F1 calibré micro 0,382 / macro 0,287 / weighted 0,455 / samples 0,396 (cf. `ensemble3_report.txt`). Vs ensemble à 2 de référence recalculé dans la même session (0,889 / 0,813 / 0,804 — identique à EXP-CV-12) : +0,002 micro, +0,001 macro, +0,001 weighted, soit un classement quasi inchangé. Membre EXP-CV-05 seul recalculé : 0,867 / 0,756 / 0,754 (conforme à son archive). **Artefacts :** `archives/2026_12_09_results_dinov2_ensemble3/` — `ensemble3_report.txt`, `best_thresholds_ensemble3.json`, `probs_ensemble3.npz`, log de run.
- **Analyse TP/FP/FN (même session)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | Ensemble à 2 (référence EXP-CV-12) | 1 329 | 4 138 | 343 | 18 547 | 0,243 | 0,795 | 0,372 | 0,165 | 0,511 | 0,242 |
  | Fixe 0,50 | Ensemble à 3 (+ EXP-CV-05) | 1 338 | 4 106 | 334 | 18 579 | 0,246 | 0,800 | 0,376 | 0,170 | 0,491 | 0,242 |
  | Calibré | Ensemble à 2 (référence EXP-CV-12) | 1 003 | 2 283 | 669 | 20 402 | 0,305 | 0,600 | 0,405 | 0,274 | 0,437 | 0,305 |
  | Calibré | Ensemble à 3 (+ EXP-CV-05) | 957 | 2 377 | 715 | 20 308 | 0,287 | 0,572 | 0,382 | 0,261 | 0,428 | 0,287 |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **mitigée, en faveur de la référence à 2 en calibré**. En fixe, l'ajout est très légèrement favorable (TP +9, FP −32, précision micro +0,003, F1 macro inchangé). En calibré, il dégrade tout : TP −46, FP +94, précision micro −0,018, F1 micro −0,023 et macro −0,018. À poids égal (1/3), le membre ConvNeXt — le plus faible des trois en classement propre — tire la moyenne calibrée vers le bas malgré une décorrélation réelle entre backbones.
- **Verdict :** **équivalence au sens des critères figés avant run, non remplacement** — AUC macro test 0,814 ∈ [0,803 ; 0,818) requis pour l'équivalence, < 0,818 requis pour le remplacement ; F1 micro calibré 0,382 < 0,395 (garde-fou du concluant non tenu, et en recul de 0,023 vs la référence). L'hypothèse de décorrélation inter-backbones n'est pas infirmée (micro/weighted fixes légèrement en hausse) mais le poids égal de 1/3 est trop fort pour un membre à macro propre 0,756 face à deux membres DINOv2 à 0,784-0,797. **Reste à trancher :** conserver l'ensemble à 2 EXP-CV-12 (revert du script, comme EXP-CV-10), ou valider l'ensemble à 3 malgré l'équivalence, ou tester une pondération réduite du membre ConvNeXt (ex. 0,4/0,4/0,2) comme variable séparée — avec le risque consigné de sur-ajustement si la pondération est choisie sur le test.
- **Décision du 09/12/2026 : ensemble à 2 EXP-CV-12 conservé comme référence, ajout d'EXP-CV-05 écarté.** Script `src/ensemble_3models.py` supprimé (revert), branche EXP-CV-13 supprimée après report de cette entrée sur la branche de référence ; artefacts conservés dans `archives/2026_12_09_results_dinov2_ensemble3/`. Pas de nouveau tag : la référence reste l'ensemble EXP-CV-07+EXP-CV-09 (`v1.4-cv-ensemble-exp12`). Une pondération réduite du membre ConvNeXt ou l'ajout d'un autre membre archivé restent possibles comme expériences séparées.


### EXP-CV-14 — ConvNeXt (config EXP-CV-05) sur `dataset_ml` enrichi (14 217 pochettes, 25 genres) (10/12/2026, complété)

- **Question / hypothèse :** le scraping complété a produit un nouveau `data/dataset_ml.json` de **14 217 pochettes** (contre 10 645) couvrant les 3 718 pochettes orphelines du dossier, avec **25 genres** (Alternative 45 et Goregrind 48 réintroduits ; Nu 81, Pagan 60 ; plus petit support test attendu ~5 pochettes). On repart sur ce dataset (décision du 10/12/2026) : la meilleure configuration ConvNeXt unique (EXP-CV-05, macro 0,755 sur l'ancien dataset_ml) ré-entraînée à l'identique y donne la nouvelle baseline ConvNeXt. **Comparaison vs anciens chiffres indicative seulement** : dataset et split (recalculé, `random_state=42` sur 14 217) différents.
- **Variable modifiée (une seule vs EXP-CV-05) :** le contenu du dataset — les chaînes de chemin `json_path` pointent vers le nouveau `data/dataset_ml.json` dans `src/dataset.py`, `src/train.py`, `src/evaluate.py` (et les scripts des EXP-CV-15/20/21) ; **aucune ligne du corps du code n'est modifiée**. Reste identique à EXP-CV-05 : ConvNeXt-Base full fine-tuning niveau 3 dès l'époque 4, ASL `gamma_pos=1,0`/`gamma_neg=4,0`/`clip=0,05`, augmentations train uniquement, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, 15 époques max, patience 3 sur AUC macro val.
- **Protocole figé avant run :** split recalculé sur le dataset enrichi (`random_state=42`, environ 80/10/10, 25 classes) ; archivage complet dans `archives/2026_12_10_results_convnext_ml_v2/` (modèle, seuils, figures, log train, sortie evaluate). Durée estimée ~35-40 min (train ~11 374 pochettes).
- **Critères figés avant run :** run valide si meilleure AUC macro validation > 0,60 (garde-fou) et archivage complet. Pas de seuil de remplacement vs 0,755 (dataset différent) : comparaison primaire interne à ce dataset (EXP-CV-14 vs 19 vs 20, puis ensemble EXP-CV-17).

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-14 | 0,881 | 0,759 | 0,766 | 0,353 | 0,347 | 0,184 | 0,215 |

- **Comptes TP/FP/FN (test, dérivés du résumé archivé `evaluate_convnext_ml_v2.txt`)** : 2 251 images de test, 2 251 positifs (25 genres). Compteurs recalculés depuis les précision/rappel micro et macro archivés (cohérents avec les F1 archivés).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-14 (ConvNeXt, baseline dataset enrichi) | 1 756 | 5 879 | 495 | 48 145 | 0,230 | 0,780 | 0,355 | 0,123 | 0,412 | 0,189 |
  | Calibré | EXP-CV-14 (ConvNeXt, baseline dataset enrichi) | 1 303 | 3 951 | 948 | 50 073 | 0,248 | 0,579 | 0,347 | 0,170 | 0,384 | 0,236 |

- **Trajectoire validation (AUC macro) :** 0,6556 (ep. 1) → 0,7015 (ep. 3) → 0,7219 (ep. 5) → 0,7401 (ep. 10) → **0,7493 (ep. 15, meilleur modèle)** ; 15/15 époques sans early stopping, courbe encore croissante en fin de run. Source : `archives/2026_12_10_results_convnext_ml_v2/train_convnext_ml_v2_full_log.txt` et `evaluate_convnext_ml_v2.txt`.
- **Verdict :** run valide (AUC macro validation 0,7493 > 0,60) et archivage complet. **Baseline ConvNeXt sur dataset enrichi conservée pour comparaison interne** ; elle reste nettement en dessous des deux membres DINOv2 sur ce même dataset (EXP-CV-15/20) et n'est pas incluse dans l'ensemble EXP-CV-17.
- **Artefacts :** `archives/2026_12_10_results_convnext_ml_v2/` (`best_model.pth`, `best_thresholds.json`, `evaluate_convnext_ml_v2.txt`, log train complet, ROC, 4 matrices de confusion, barres métriques).

### EXP-CV-15 — DINOv2 bloc 12 (config EXP-CV-07) sur `dataset_ml` enrichi (10/12/2026, complété)

- **Question / hypothèse :** même transition que EXP-CV-14 pour le premier membre DINOv2 (EXP-CV-07 : macro 0,784 sur l'ancien dataset_ml) : même configuration ré-entraînée sur le dataset enrichi (14 217 pochettes, 25 genres) donne sa performance propre en vue de la moyenne EXP-CV-17 avec EXP-CV-16.
- **Variable modifiée (une seule vs EXP-CV-07) :** le contenu du dataset uniquement (chemin `json_path` vers le nouveau `data/dataset_ml.json` dans `src/train_dinov2_phaseb.py`, corps inchangé). Reste identique : DINOv2 ViT-B/14, tête + bloc 12 dégelés, LR 1e-4 constant commun, ASL `gamma_pos=1,0`/`gamma_neg=4,0`/`clip=0,05`, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, augmentations train uniquement, 15 époques max, patience 3 sur AUC macro val, split 42 recalculé (25 classes).
- **Protocole figé avant run :** archivage complet dans `archives/2026_12_10_results_dinov2_phaseb_ml_v2/` (modèle, seuils, figures, log train, sortie evaluate, UMAP du run). Durée estimée ~18 min.
- **Critères figés avant run :** membre compétent si meilleure AUC macro validation > 0,60 et archivage complet ; valeur d'ensemble jugée en EXP-CV-17.

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-15 | 0,891 | 0,799 | 0,787 | 0,365 | 0,417 | 0,206 | 0,241 |

- **Comptes TP/FP/FN (test, issus du rapport d'ensemble archivé `archives/2026_12_10_results_dinov2_ensemble_ml_v2/ensemble_report.txt`, membres recalculés même session ; le rapport nomme ce membre « EXP-CV-19 (bloc 12, dataset_ml) », numérotation antérieure à la renumérotation)** : 2 251 images de test, 25 genres. Comparaison au ConvNeXt du même dataset (EXP-CV-14, dérivé du résumé archivé).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-14 (ConvNeXt, baseline dataset enrichi) | 1 756 | 5 879 | 495 | 48 145 | 0,230 | 0,780 | 0,355 | 0,123 | 0,412 | 0,189 |
  | Fixe 0,50 | EXP-CV-15 (DINOv2 bloc 12) | 1 769 | 5 629 | 482 | 27 220 | 0,239 | 0,786 | 0,367 | 0,157 | 0,434 | 0,207 |
  | Calibré | EXP-CV-14 (ConvNeXt, baseline dataset enrichi) | 1 303 | 3 951 | 948 | 50 073 | 0,248 | 0,579 | 0,347 | 0,170 | 0,384 | 0,236 |
  | Calibré | EXP-CV-15 (DINOv2 bloc 12) | 1 329 | 2 838 | 922 | 30 011 | 0,319 | 0,590 | 0,414 | 0,196 | 0,354 | 0,241 |

- **Trajectoire validation (AUC macro) :** 0,7749 (ep. 1) → 0,8020 (ep. 2) → **0,8094 (ep. 3, meilleur modèle)**, puis reflux (ep. 4 : 0,7998 ; ep. 5 : 0,7947 ; ep. 6 : 0,7768) et early stopping à l'époque 6. Source : `archives/2026_12_10_results_dinov2_phaseb_ml_v2/train_dinov2_phaseb_ml_v2_full_log.txt` et `evaluate_dinov2_phaseb_ml_v2.txt`.
- **Verdict :** **membre compétent conservé** — meilleure AUC macro validation 0,8094 > 0,60, archivage complet, et meilleur modèle unique sur le dataset enrichi (AUC macro test 0,799). C'est le membre de référence contre lequel l'ensemble EXP-CV-17 est jugé.
- **Artefacts :** `archives/2026_12_10_results_dinov2_phaseb_ml_v2/` (`best_model_dinov2_phaseb.pth`, `best_thresholds.json`, `evaluate_dinov2_phaseb_ml_v2.txt`, log train complet, ROC, 4 matrices de confusion, barres métriques, UMAP 2D/3D).

### EXP-CV-16 — DINOv2 4 blocs (config EXP-CV-09) sur `dataset_ml` enrichi (10/12/2026, complété)

- **Question / hypothèse :** même transition que EXP-CV-14/19 pour le second membre DINOv2 et meilleur modèle unique sur l'ancien dataset_ml (EXP-CV-09 : macro 0,797) : nouvelle baseline « meilleur modèle unique » sur le dataset enrichi, et second membre de la moyenne EXP-CV-17.
- **Variable modifiée (une seule vs EXP-CV-09) :** le contenu du dataset uniquement (chemin `json_path` vers le nouveau `data/dataset_ml.json` dans `src/train_dinov2_4blocks.py`, corps inchangé). Reste identique : DINOv2 ViT-B/14, tête + blocs 9-12 dégelés (28,8 M paramètres), LR 1e-4 constant commun, ASL `gamma_pos=1,0`/`gamma_neg=4,0`/`clip=0,05`, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, augmentations train uniquement, 15 époques max, patience 3 sur AUC macro val, split 42 recalculé (25 classes).
- **Protocole figé avant run :** archivage complet dans `archives/2026_12_10_results_dinov2_4blocks_ml_v2/` (modèle, seuils, figures, log train, sortie evaluate, UMAP du run). Durée estimée ~18 min.
- **Critères figés avant run :** run valide si meilleure AUC macro validation > 0,60 et archivage complet ; comparaison primaire interne au dataset enrichi. **EXP-CV-17 (prévue, critères figés ici) :** moyenne simple des probabilités d'EXP-CV-15 et EXP-CV-16 (inférence seule, seuils recalibrés sur validation par l'ensemble, membres seuls recalculés même session) — concluante si AUC macro test ≥ meilleur membre unique + 0,005 **et** F1 micro calibré sans chute > 0,01 vs ce membre. ConvNeXt EXP-CV-14 non inclus dans la moyenne (évalué seul).

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-16 | 0,894 | 0,796 | 0,794 | 0,375 | 0,400 | 0,215 | 0,249 |

- **Comptes TP/FP/FN (test, issus du rapport d'ensemble archivé `archives/2026_12_10_results_dinov2_ensemble_ml_v2/ensemble_report.txt`, membres recalculés même session ; le rapport nomme ce membre « EXP-CV-20 (4 blocs, dataset_ml) », numérotation antérieure à la renumérotation)** : 2 251 images de test, 25 genres. Comparaison au meilleur membre unique du même dataset (EXP-CV-15).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-15 (DINOv2 bloc 12, référence dataset enrichi) | 1 769 | 5 629 | 482 | 27 220 | 0,239 | 0,786 | 0,367 | 0,157 | 0,434 | 0,207 |
  | Fixe 0,50 | EXP-CV-16 (DINOv2 4 blocs) | 1 762 | 5 358 | 489 | 27 491 | 0,247 | 0,783 | 0,376 | 0,148 | 0,450 | 0,217 |
  | Calibré | EXP-CV-15 (DINOv2 bloc 12, référence dataset enrichi) | 1 329 | 2 838 | 922 | 30 011 | 0,319 | 0,590 | 0,414 | 0,196 | 0,354 | 0,241 |
  | Calibré | EXP-CV-16 (DINOv2 4 blocs) | 1 363 | 3 175 | 888 | 29 674 | 0,300 | 0,606 | 0,402 | 0,207 | 0,390 | 0,252 |

- **Trajectoire validation (AUC macro) :** 0,6991 (ep. 1) → 0,7791 (ep. 2) → 0,7930 (ep. 3) → **0,8075 (ep. 5, meilleur modèle)**, puis ep. 6 : 0,7956, ep. 7 : 0,8068, ep. 8 : 0,8016 et early stopping à l'époque 8. Source : `archives/2026_12_10_results_dinov2_4blocks_ml_v2/train_dinov2_4blocks_ml_v2_full_log.txt` et `evaluate_dinov2_4blocks_ml_v2.txt`.
- **Verdict :** **run valide et second membre conservé** — meilleure AUC macro validation 0,8075 > 0,60, archivage complet. Sur le dataset enrichi, il est très proche du bloc 12 (0,796 contre 0,799) : le bloc 12 reste le meilleur membre unique, et les deux membres sont quasi égaux, point de départ favorable à la moyenne EXP-CV-17.
- **Artefacts :** `archives/2026_12_10_results_dinov2_4blocks_ml_v2/` (`best_model_dinov2_4blocks.pth`, `best_thresholds.json`, `evaluate_dinov2_4blocks_ml_v2.txt`, log train complet, ROC, 4 matrices de confusion, barres métriques, UMAP 2D/3D).

### EXP-CV-17 — Ensemble sur `dataset_ml` enrichi : moyenne EXP-CV-15 + EXP-CV-16 (10/12/2026, complété)

- **Question / hypothèse :** sur le dataset enrichi (14 217 pochettes, 25 genres), la moyenne des probabilités des deux DINOv2 ré-entraînés dépasse-t-elle le meilleur membre seul, comme sur les anciens labels (EXP-CV-12 : +0,016 macro) ?
- **Variable modifiée (une seule vs EXP-CV-12) :** les membres et le dataset — mêmes protocoles ré-entraînés sur le nouveau `dataset_ml.json` (EXP-CV-15/20). Inférence seule : moyenne 0,5/0,5 des probabilités sigmoid, seuils recalibrés sur validation par l'ensemble avec `find_best_thresholds_per_class` (`src/evaluate.py`, protocole inchangé), membres seuls recalculés même session. Seules les chaînes de chemin de `src/ensemble_dinov2.py` (membres + `json_path`) pointent vers les archives du dataset enrichi et `data/dataset_ml.json` ; corps inchangé. ConvNeXt EXP-CV-14 exclu de la moyenne. Aucun poids modifié, aucun entraînement.
- **Protocole figé avant run :** même split (`random_state=42`) recalculé sur le dataset enrichi via `get_dataloaders` ; métriques test complètes (AUC micro/macro/weighted, F1 fixe + calibré micro/macro/weighted/samples, TP/FP/FN/P/R fixe et calibré) pour l'ensemble **et** pour chaque membre seul dans la même session ; sorties : rapport texte, seuils d'ensemble JSON, probabilités val/test NPZ dans l'archive. Durée estimée ~5 min (2 modèles × val+test).
- **Critères figés avant run (repris de l'entrée EXP-CV-16) :** concluant si AUC macro test ≥ meilleur membre unique + 0,005 **et** F1 micro calibré sans chute > 0,01 vs ce membre.

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-17 | 0,901 | 0,817 | 0,807 | 0,388 | 0,436 | 0,233 | 0,255 |

- **Comptes TP/FP/FN (test, issus du rapport d'ensemble archivé `archives/2026_12_10_results_dinov2_ensemble_ml_v2/ensemble_report.txt`)** : 2 251 images de test, 25 genres. Comparaison des deux membres et de l'ensemble (même session).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-15 (bloc 12) | 1 769 | 5 629 | 482 | 27 220 | 0,239 | 0,786 | 0,367 | 0,157 | 0,434 | 0,207 |
  | Fixe 0,50 | EXP-CV-16 (4 blocs) | 1 762 | 5 358 | 489 | 27 491 | 0,247 | 0,783 | 0,376 | 0,148 | 0,450 | 0,217 |
  | Fixe 0,50 | **EXP-CV-17 (ensemble 15+16)** | **1 793** | **5 193** | **458** | **27 656** | **0,257** | **0,797** | **0,388** | **0,172** | **0,451** | **0,233** |
  | Calibré | EXP-CV-15 (bloc 12) | 1 329 | 2 838 | 922 | 30 011 | 0,319 | 0,590 | 0,414 | 0,196 | 0,354 | 0,241 |
  | Calibré | EXP-CV-16 (4 blocs) | 1 363 | 3 175 | 888 | 29 674 | 0,300 | 0,606 | 0,402 | 0,207 | 0,390 | 0,252 |
  | Calibré | **EXP-CV-17 (ensemble 15+16)** | 1 249 | **2 235** | 1 002 | **30 614** | **0,358** | 0,555 | **0,436** | **0,233** | 0,327 | **0,255** |

- **Résultats détaillés :** inférence seule. **Ensemble test :** AUC micro 0,901 / macro **0,817** / weighted 0,807 ; F1 fixe micro 0,388 / macro 0,233 ; F1 calibré micro **0,436** / macro 0,255. En fixe : TP 1 793, FP 5 193, FN 458, précision micro 0,257, rappel micro 0,797. En calibré : TP 1 249, FP 2 235, FN 1 002, précision micro 0,358, rappel micro 0,555. Membres seuls recalculés même session : EXP-CV-15 (0,891 / 0,799 / 0,787 ; F1 micro calibré 0,414) et EXP-CV-16 (0,894 / 0,796 / 0,794 ; F1 micro calibré 0,402). Source : `archives/2026_12_10_results_dinov2_ensemble_ml_v2/ensemble_report.txt`.
- **Verdict :** **concluant au sens des critères figés avant run** — AUC macro 0,817 ≥ meilleur membre (EXP-CV-15, 0,799) + 0,005 (0,804), soit +0,018 ; F1 micro calibré 0,436 ≥ 0,414 du meilleur membre (+0,022), sans chute. **L'ensemble EXP-CV-15 + EXP-CV-16 devient la référence globale courante** sur le dataset enrichi.
- **Artefacts :** `archives/2026_12_10_results_dinov2_ensemble_ml_v2/` (`ensemble_report.txt`, `ensemble_report_ml_v2.txt`, `best_thresholds_ensemble.json`, `probs_ensemble.npz`). Aucun nouveau `.pth` : la référence-ensemble est constituée des deux checkpoints archivés EXP-CV-15/20, de leurs seuils propres et des seuils d'ensemble, inférés par `src/ensemble_dinov2.py`.

### EXP-CV-18 — Re-baseline ConvNeXt (config EXP-CV-05) sur `dataset_discogs_cleaned` (10/12/2026, complété)

- **Question / hypothèse :** sur le dataset Discogs nettoyé (`data/dataset_discogs_cleaned.json`, 13 033 pochettes, 20 genres — labels dérivés des styles Discogs par pochette), la meilleure configuration ConvNeXt unique (EXP-CV-05 : ASL + augmentations, macro test 0,755 sur l'ancien dataset_ml à labels par artiste) ré-entraînée à l'identique donne la baseline ConvNeXt sous cette définition de labels. **Les chiffres ne sont pas directement comparables aux EXP-CV-01→13 ni aux EXP-CV-14→21** (définitions de labels, nombre de genres et split différents) : la comparaison primaire est **interne au dataset Discogs** (EXP-CV-18 vs EXP-CV-19 vs EXP-CV-20, puis ensemble EXP-CV-21).
- **Variable modifiée (une seule vs EXP-CV-05) :** le dataset — les chaînes de chemin `json_path` pointent vers `data/dataset_discogs_cleaned.json` dans `src/dataset.py`, `src/train.py` et `src/evaluate.py` ; **aucune ligne du corps du code n'est modifiée**. Reste identique à EXP-CV-05 : ConvNeXt-Base full fine-tuning niveau 3 dès l'époque 4, ASL `gamma_pos=1,0`/`gamma_neg=4,0`/`clip=0,05`, augmentations train uniquement, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, 15 époques max, patience 3 sur AUC macro val.
- **Protocole figé avant run :** split recalculé sur le dataset Discogs (`random_state=42`, environ 80/10/10, 20 classes) ; archivage complet dans `archives/2026_12_10_results_convnext_discogs/` (modèle, seuils, figures, log train, sortie evaluate).
- **Critères figés avant run :** run valide si meilleure AUC macro validation > 0,60 (garde-fou) et archivage complet. Pas de seuil de remplacement vs les références des autres définitions de labels : comparaison primaire interne au dataset Discogs.

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-18 | 0,877 | 0,767 | 0,769 | 0,363 | 0,403 | 0,201 | 0,245 |

- **Comptes TP/FP/FN (test, dérivés du résumé archivé `evaluate_convnext_discogs.txt`)** : 1 874 images de test, 1 874 positifs (20 genres). Compteurs recalculés depuis les précision/rappel micro et macro archivés (cohérents avec les F1 archivés).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-18 (ConvNeXt, baseline dataset Discogs) | 1 499 | 5 018 | 375 | 30 588 | 0,230 | 0,800 | 0,357 | 0,157 | 0,498 | 0,239 |
  | Calibré | EXP-CV-18 (ConvNeXt, baseline dataset Discogs) | 1 068 | 2 355 | 806 | 33 251 | 0,312 | 0,570 | 0,403 | 0,197 | 0,365 | 0,256 |

- **Trajectoire validation (AUC macro) :** 0,6604 (ep. 1) → 0,7055 (ep. 3) → 0,7266 (ep. 5) → 0,7454 (ep. 10) → **0,7517 (ep. 15, meilleur modèle)** ; 15/15 époques sans early stopping, courbe encore croissante en fin de run. Source : `archives/2026_12_10_results_convnext_discogs/train_convnext_discogs_full_log.txt` et `evaluate_convnext_discogs.txt`.
- **Verdict :** run valide (AUC macro validation 0,7517 > 0,60) et archivage complet. **Baseline ConvNeXt Discogs établie** ; elle reste en dessous des deux membres DINOv2 Discogs (EXP-CV-19/24) et n'est pas incluse dans l'ensemble EXP-CV-21, dans la continuité du choix fait pour EXP-CV-14/21.
- **Artefacts :** `archives/2026_12_10_results_convnext_discogs/` (`best_model.pth`, `best_thresholds.json`, `evaluate_convnext_discogs.txt`, log train complet, ROC, 4 matrices de confusion, barres métriques).

### EXP-CV-19 — Re-baseline DINOv2 bloc 12 (config EXP-CV-07) sur `dataset_discogs_cleaned` (10/12/2026, complété)

- **Question / hypothèse :** même transition de labels qu'EXP-CV-18, pour le premier membre DINOv2 de l'ensemble de référence (EXP-CV-07 : bloc 12 dégelé, macro test 0,784 sur les anciens labels) : même configuration ré-entraînée sur le dataset Discogs (13 033 pochettes, 20 genres) donne sa performance propre en vue de la moyenne EXP-CV-21 avec EXP-CV-20.
- **Variable modifiée (une seule vs EXP-CV-07) :** le dataset uniquement (chemin `json_path` vers `data/dataset_discogs_cleaned.json` dans `src/train_dinov2_phaseb.py`, corps inchangé). Reste identique : DINOv2 ViT-B/14, tête + bloc 12 dégelés, LR 1e-4 constant commun, ASL `gamma_pos=1,0`/`gamma_neg=4,0`/`clip=0,05`, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, augmentations train uniquement, 15 époques max, patience 3 sur AUC macro val, split 42 recalculé (20 classes).
- **Protocole figé avant run :** archivage complet dans `archives/2026_12_10_results_dinov2_phaseb_discogs/` (modèle, seuils, figures, log train, sortie evaluate).
- **Critères figés avant run :** membre compétent si meilleure AUC macro validation > 0,60 (garde-fou) et archivage complet ; la valeur d'ensemble sera jugée en EXP-CV-21 aux critères figés d'ensemble (macro ≥ meilleur membre + 0,005 et F1 micro calibré sans chute > 0,01).

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-19 | 0,881 | 0,801 | 0,783 | 0,354 | 0,398 | 0,211 | 0,233 |

- **Comptes TP/FP/FN (test, issus du rapport d'ensemble archivé `archives/2026_12_10_results_dinov2_ensemble_discogs/ensemble_report.txt`, membres recalculés même session ; le rapport nomme ce membre « EXP-CV-23 (bloc 12, dataset_discogs) », numérotation antérieure à la renumérotation)** : 1 874 images de test, 20 genres. Comparaison au ConvNeXt du même dataset (EXP-CV-18, dérivé du résumé archivé).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-18 (ConvNeXt, baseline dataset Discogs) | 1 499 | 5 018 | 375 | 30 588 | 0,230 | 0,800 | 0,357 | 0,157 | 0,498 | 0,239 |
  | Fixe 0,50 | EXP-CV-19 (DINOv2 bloc 12) | 1 560 | 5 325 | 314 | 18 801 | 0,227 | 0,832 | 0,356 | 0,140 | 0,502 | 0,213 |
  | Calibré | EXP-CV-18 (ConvNeXt, baseline dataset Discogs) | 1 068 | 2 355 | 806 | 33 251 | 0,312 | 0,570 | 0,403 | 0,197 | 0,365 | 0,256 |
  | Calibré | EXP-CV-19 (DINOv2 bloc 12) | 1 073 | 2 460 | 801 | 21 666 | 0,304 | 0,573 | 0,397 | 0,188 | 0,377 | 0,232 |

- **Trajectoire validation (AUC macro) :** 0,7671 (ep. 1) → **0,7907 (ep. 2, meilleur modèle)**, puis ep. 3 : 0,7896, ep. 4 : 0,7856, ep. 5 : 0,7789 et early stopping à l'époque 5 (patience 3). Convergence très rapide, comme en EXP-CV-07. Source : `archives/2026_12_10_results_dinov2_phaseb_discogs/train_dinov2_phaseb_discogs_full_log.txt` et `evaluate_dinov2_phaseb_discogs.txt`.
- **Verdict :** **membre compétent conservé** — meilleure AUC macro validation 0,7907 > 0,60, archivage complet, et **meilleur membre unique sur le dataset Discogs** (AUC macro test 0,801). C'est le membre de référence contre lequel l'ensemble EXP-CV-21 est jugé.
- **Artefacts :** `archives/2026_12_10_results_dinov2_phaseb_discogs/` (`best_model_dinov2_phaseb.pth`, `best_thresholds.json`, `evaluate_dinov2_phaseb_discogs.txt`, log train complet, ROC, 4 matrices de confusion, barres métriques).

### EXP-CV-20 — Re-baseline DINOv2 4 blocs (config EXP-CV-09) sur `dataset_discogs_cleaned` (10/12/2026, complété)

- **Question / hypothèse :** même transition de labels qu'EXP-CV-18/23, pour le second membre DINOv2 et meilleur modèle unique sur les anciens labels (EXP-CV-09 : macro 0,797) : nouvelle baseline « meilleur modèle unique » sous les labels Discogs, et second membre de la moyenne EXP-CV-21.
- **Variable modifiée (une seule vs EXP-CV-09) :** le dataset uniquement (chemin `json_path` vers `data/dataset_discogs_cleaned.json` dans `src/train_dinov2_4blocks.py`, corps inchangé). Reste identique : DINOv2 ViT-B/14, tête + blocs 9-12 dégelés, LR 1e-4 constant commun, ASL `gamma_pos=1,0`/`gamma_neg=4,0`/`clip=0,05`, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, augmentations train uniquement, 15 époques max, patience 3 sur AUC macro val, split 42 recalculé (20 classes).
- **Protocole figé avant run :** archivage complet dans `archives/2026_12_10_results_dinov2_4blocks_discogs/` (modèle, seuils, figures, log train, sortie evaluate).
- **Critères figés avant run :** run valide si meilleure AUC macro validation > 0,60 (garde-fou) et archivage complet ; comparaison primaire interne au dataset Discogs. **EXP-CV-21 (prévue, critères figés ici) :** moyenne simple des probabilités d'EXP-CV-19 et EXP-CV-20 (inférence seule, seuils recalibrés sur validation par l'ensemble, membres seuls recalculés même session) — concluante si AUC macro test ≥ meilleur membre unique + 0,005 **et** F1 micro calibré sans chute > 0,01 vs ce membre. ConvNeXt EXP-CV-18 non inclus dans la moyenne.

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-20 | 0,882 | 0,785 | 0,789 | 0,380 | 0,418 | 0,232 | 0,249 |

- **Comptes TP/FP/FN (test, issus du rapport d'ensemble archivé `archives/2026_12_10_results_dinov2_ensemble_discogs/ensemble_report.txt`, membres recalculés même session ; le rapport nomme ce membre « EXP-CV-24 (4 blocs, dataset_discogs) », numérotation antérieure à la renumérotation)** : 1 874 images de test, 20 genres. Comparaison au membre bloc 12 du même dataset (EXP-CV-19).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-19 (DINOv2 bloc 12, référence dataset Discogs) | 1 560 | 5 325 | 314 | 18 801 | 0,227 | 0,832 | 0,356 | 0,140 | 0,502 | 0,213 |
  | Fixe 0,50 | EXP-CV-20 (DINOv2 4 blocs) | 1 454 | 4 286 | 420 | 19 840 | 0,253 | 0,776 | 0,382 | 0,166 | 0,486 | 0,234 |
  | Calibré | EXP-CV-19 (DINOv2 bloc 12, référence dataset Discogs) | 1 073 | 2 460 | 801 | 21 666 | 0,304 | 0,573 | 0,397 | 0,188 | 0,377 | 0,232 |
  | Calibré | EXP-CV-20 (DINOv2 4 blocs) | 1 063 | 2 153 | 811 | 21 973 | 0,331 | 0,567 | 0,418 | 0,206 | 0,352 | 0,249 |

- **Trajectoire validation (AUC macro) :** 0,7412 (ep. 1) → 0,7660 (ep. 2) → 0,7765 (ep. 3) → 0,7789 (ep. 4) → 0,7780 (ep. 5) → **0,7829 (ep. 6, meilleur modèle)**, puis ep. 7 : 0,7715, ep. 8 : 0,7810, ep. 9 : 0,7679 et early stopping à l'époque 9. Source : `archives/2026_12_10_results_dinov2_4blocks_discogs/train_dinov2_4blocks_discogs_full_log.txt` et `evaluate_dinov2_4blocks_discogs.txt`.
- **Verdict :** **run valide et second membre conservé** — meilleure AUC macro validation 0,7829 > 0,60, archivage complet. Sur le dataset Discogs, il est en dessous du bloc 12 en AUC macro (0,785 contre 0,801) mais au-dessus en F1 micro calibré (0,418 contre 0,398) : les deux membres sont complémentaires, point de départ de la moyenne EXP-CV-21.
- **Artefacts :** `archives/2026_12_10_results_dinov2_4blocks_discogs/` (`best_model_dinov2_4blocks.pth`, `best_thresholds.json`, `evaluate_dinov2_4blocks_discogs.txt`, log train complet, ROC, 4 matrices de confusion, barres métriques).

### EXP-CV-21 — Ensemble Discogs : moyenne EXP-CV-19 + EXP-CV-20 (10/12/2026, complété)

- **Question / hypothèse :** sous les labels Discogs par pochette, la moyenne des probabilités des deux DINOv2 ré-entraînés (EXP-CV-19 bloc 12, macro test 0,801 ; EXP-CV-20 4 blocs, macro test 0,785) dépasse-t-elle le meilleur membre seul, comme sur les labels par artiste (EXP-CV-12 : +0,016 macro) et sur le dataset enrichi (EXP-CV-17 : +0,018 macro) ?
- **Variable modifiée (une seule vs EXP-CV-12) :** les membres et le dataset — mêmes protocoles ré-entraînés sur `data/dataset_discogs_cleaned.json` (EXP-CV-19/24). Inférence seule : moyenne 0,5/0,5 des probabilités sigmoid, seuils recalibrés sur validation par l'ensemble avec `find_best_thresholds_per_class` (`src/evaluate.py`, protocole inchangé), membres seuls recalculés même session. Seules les chaînes de chemin de `src/ensemble_dinov2.py` (membres, `json_path`, `--out-dir` par défaut) pointent vers les archives Discogs et `data/dataset_discogs_cleaned.json` ; corps inchangé. ConvNeXt EXP-CV-18 exclu de la moyenne. Aucun poids modifié, aucun entraînement.
- **Protocole figé avant run :** même split (`random_state=42`) recalculé sur le dataset Discogs via `get_dataloaders` ; métriques test complètes (AUC micro/macro/weighted, F1 fixe + calibré micro/macro/weighted/samples, TP/FP/FN/P/R fixe et calibré) pour l'ensemble **et** pour chaque membre seul dans la même session ; sorties : rapport texte, seuils d'ensemble JSON, probabilités val/test NPZ dans l'archive. Durée estimée ~5 min (2 modèles × val+test).
- **Critères figés avant run (repris de l'entrée EXP-CV-20, règles d'ensemble figées) :** concluant si AUC macro test ≥ meilleur membre unique + 0,005 **et** F1 micro calibré sans chute > 0,01 vs ce membre ; équivalence / non concluant sinon, sans modification.

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-21 | 0,892 | 0,811 | 0,804 | 0,384 | 0,408 | 0,228 | 0,271 |

- **Comptes TP/FP/FN (test, issus du rapport d'ensemble archivé `archives/2026_12_10_results_dinov2_ensemble_discogs/ensemble_report.txt`)** : 1 874 images de test, 20 genres. Comparaison des deux membres et de l'ensemble (même session).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-19 (bloc 12) | 1 560 | 5 325 | 314 | 18 801 | 0,227 | 0,832 | 0,356 | 0,140 | 0,502 | 0,213 |
  | Fixe 0,50 | EXP-CV-20 (4 blocs) | 1 454 | 4 286 | 420 | 19 840 | 0,253 | 0,776 | 0,382 | 0,166 | 0,486 | 0,234 |
  | Fixe 0,50 | **EXP-CV-21 (ensemble 19+20)** | 1 518 | 4 522 | 356 | 19 604 | 0,251 | 0,810 | **0,384** | 0,162 | 0,477 | 0,228 |
  | Calibré | EXP-CV-19 (bloc 12) | 1 073 | 2 460 | 801 | 21 666 | 0,304 | 0,573 | 0,397 | 0,188 | 0,377 | 0,232 |
  | Calibré | EXP-CV-20 (4 blocs) | 1 063 | 2 153 | 811 | 21 973 | 0,331 | 0,567 | 0,418 | 0,206 | 0,352 | 0,249 |
  | Calibré | **EXP-CV-21 (ensemble 19+20)** | 1 037 | 2 167 | 837 | 21 959 | 0,324 | 0,553 | 0,408 | **0,242** | **0,404** | **0,271** |

- **Résultats détaillés :** inférence seule. **Ensemble test :** AUC micro 0,892 / macro **0,811** / weighted 0,804 ; F1 fixe micro 0,384 / macro 0,228 ; F1 calibré micro **0,408** / macro 0,271. En fixe : TP 1 518, FP 4 522, FN 356, précision micro 0,251, rappel micro 0,810. En calibré : TP 1 037, FP 2 167, FN 837, précision micro 0,324, rappel micro 0,553. Membres seuls recalculés même session : EXP-CV-19 (0,881 / 0,801 / 0,783 ; F1 micro calibré 0,398) et EXP-CV-20 (0,882 / 0,785 / 0,789 ; F1 micro calibré 0,418). Source : `archives/2026_12_10_results_dinov2_ensemble_discogs/ensemble_report.txt`.
- **Verdict :** **concluant au sens interne au dataset Discogs** — AUC macro 0,811 ≥ meilleur membre (EXP-CV-19) + 0,005 (0,806), soit +0,010 ; F1 micro calibré 0,408 ≥ 0,398 du meilleur membre en macro (+0,010), sans chute > 0,01 (et à −0,010 exactement vs EXP-CV-20, meilleur membre en F1 micro calibré). **EXP-CV-21 est la référence interne au dataset Discogs.** Elle reste en dessous de la référence globale EXP-CV-17 sur le dataset enrichi (0,817 / 0,436) : **aucun gain net du passage aux labels Discogs par pochette** au regard de la référence globale, les définitions de labels et les splits étant par ailleurs différents.
- **Artefacts :** `archives/2026_12_10_results_dinov2_ensemble_discogs/` (`ensemble_report.txt`, `ensemble_report_discogs.txt`, `best_thresholds_ensemble.json`, `probs_ensemble.npz`, log de run). Aucun nouveau `.pth` : la référence-ensemble interne Discogs est constituée des deux checkpoints archivés EXP-CV-19/24, de leurs seuils propres et des seuils d'ensemble, inférés par `src/ensemble_dinov2.py`.

### EXP-CV-22 — Re-baseline ConvNeXt (config EXP-CV-05) sur `dataset_hybrid` (14/12/2026, complété)

- **Question / hypothèse :** sur le dataset hybride (`data/dataset_hybrid.json` : 14 311 entrées, 14 139 pochettes présentes sur le disque, 20 genres, labels par pochette — 12 913 pochettes labellisées depuis les styles Discogs, 1 226 labellisées Metal Archives quand les styles Discogs manquent), la meilleure configuration ConvNeXt unique (EXP-CV-05 : ASL + augmentations, macro test 0,755 sur l'ancien dataset_ml à labels par artiste) ré-entraînée à l'identique donne la baseline ConvNeXt sous cette définition de labels. **Les chiffres ne sont pas directement comparables aux EXP-CV-01→21** (définitions de labels et splits différents) : la comparaison primaire est **interne au dataset hybride** (EXP-CV-22 vs EXP-CV-23 vs EXP-CV-24, puis ensemble EXP-CV-25).
- **Variable modifiée (une seule vs EXP-CV-05) :** le dataset — les chaînes de chemin `json_path` pointent vers `data/dataset_hybrid.json` dans `src/dataset.py`, `src/train.py` et `src/evaluate.py` ; **aucune ligne du corps du code n'est modifiée**. Reste identique à EXP-CV-05 : ConvNeXt-Base full fine-tuning niveau 3 dès l'époque 4, ASL `gamma_pos=1,0`/`gamma_neg=4,0`/`clip=0,05`, augmentations train uniquement, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, 15 époques max, patience 3 sur AUC macro val.
- **Protocole figé avant run :** split recalculé sur le dataset hybride (`random_state=42`, 11 293 train / 1 432 validation / 1 414 test, 20 classes) ; les 172 entrées du fichier dont la pochette est absente du disque (toutes Metal Archives) sont écartées par le filtre existant de `get_dataloaders` ; archivage complet dans `archives/2026_12_14_results_convnext_hybrid/` (modèle, seuils, figures, log train, sortie evaluate).
- **Critères figés avant run :** run valide si meilleure AUC macro validation > 0,60 (garde-fou) et archivage complet. Pas de seuil de remplacement vs les références des autres définitions de labels : comparaison primaire interne au dataset hybride.

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-22 | 0,872 | 0,754 | 0,767 | 0,359 | 0,403 | 0,222 | 0,232 |

- **Comptes TP/FP/FN (test, dérivés du résumé archivé `evaluate_convnext_hybrid.txt`)** : 1 414 images de test, 2 030 positifs (20 genres). Compteurs recalculés depuis les précision/rappel micro et macro archivés (cohérents avec les F1 archivés).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-22 (ConvNeXt, baseline dataset hybride) | 1 604 | 5 370 | 426 | 20 880 | 0,230 | 0,790 | 0,356 | 0,159 | 0,467 | 0,237 |
  | Calibré | EXP-CV-22 (ConvNeXt, baseline dataset hybride) | 1 188 | 2 682 | 842 | 23 568 | 0,307 | 0,585 | 0,403 | 0,193 | 0,348 | 0,248 |

- **Trajectoire validation (AUC macro) :** 0,6908 (ep. 1) → 0,7275 (ep. 3) → 0,7420 (ep. 4) → 0,7520 (ep. 6) → 0,7571 (ep. 8) → 0,7607 (ep. 10) → **0,7656 (ep. 15, meilleur modèle)** ; 15/15 époques sans early stopping, courbe encore croissante en fin de run. Source : `archives/2026_12_14_results_convnext_hybrid/train_convnext_hybrid_full_log.txt` et `evaluate_convnext_hybrid.txt`.
- **Verdict :** run valide (AUC macro validation 0,7656 > 0,60) et archivage complet. **Baseline ConvNeXt hybride établie** ; elle reste en dessous des deux membres DINOv2 hybrides (EXP-CV-23/24) et n'est pas incluse dans l'ensemble EXP-CV-25, dans la continuité du choix fait pour EXP-CV-14/18.
- **Artefacts :** `archives/2026_12_14_results_convnext_hybrid/` (`best_model.pth`, `best_thresholds.json`, `evaluate_convnext_hybrid.txt`, log train complet, ROC, 4 matrices de confusion, barres métriques).

### EXP-CV-23 — Re-baseline DINOv2 bloc 12 (config EXP-CV-07) sur `dataset_hybrid` (14/12/2026, complété)

- **Question / hypothèse :** même transition de labels qu'EXP-CV-22, pour le premier membre DINOv2 de l'ensemble de référence (EXP-CV-07 : bloc 12 dégelé, macro test 0,784 sur les anciens labels) : même configuration ré-entraînée sur le dataset hybride (14 139 pochettes, 20 genres) donne sa performance propre en vue de la moyenne EXP-CV-25 avec EXP-CV-24.
- **Variable modifiée (une seule vs EXP-CV-07) :** le dataset uniquement (chemin `json_path` vers `data/dataset_hybrid.json` dans `src/train_dinov2_phaseb.py`, corps inchangé). Reste identique : DINOv2 ViT-B/14, tête + bloc 12 dégelés, LR 1e-4 constant commun, ASL `gamma_pos=1,0`/`gamma_neg=4,0`/`clip=0,05`, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, augmentations train uniquement, 15 époques max, patience 3 sur AUC macro val, split 42 recalculé (20 classes).
- **Protocole figé avant run :** archivage complet dans `archives/2026_12_14_results_dinov2_phaseb_hybrid/` (modèle, seuils, figures, log train, sortie evaluate).
- **Critères figés avant run :** membre compétent si meilleure AUC macro validation > 0,60 (garde-fou) et archivage complet ; la valeur d'ensemble sera jugée en EXP-CV-25 aux critères figés d'ensemble (macro ≥ meilleur membre + 0,005 et F1 micro calibré sans chute > 0,01).

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-23 | 0,879 | 0,785 | 0,788 | 0,354 | 0,385 | 0,217 | 0,263 |

- **Comptes TP/FP/FN (test, issus du rapport d'ensemble archivé `archives/2026_12_14_results_dinov2_ensemble_hybrid/ensemble_report.txt`, membres recalculés même session)** : 1 414 images de test, 20 genres. Comparaison au ConvNeXt du même dataset (EXP-CV-22, dérivé du résumé archivé).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-22 (ConvNeXt, baseline dataset hybride) | 1 604 | 5 370 | 426 | 20 880 | 0,230 | 0,790 | 0,356 | 0,159 | 0,467 | 0,237 |
  | Fixe 0,50 | EXP-CV-23 (DINOv2 bloc 12) | 1 663 | 5 691 | 367 | 20 559 | 0,226 | 0,819 | 0,354 | 0,151 | 0,477 | 0,217 |
  | Calibré | EXP-CV-22 (ConvNeXt, baseline dataset hybride) | 1 188 | 2 682 | 842 | 23 568 | 0,307 | 0,585 | 0,403 | 0,193 | 0,348 | 0,248 |
  | Calibré | EXP-CV-23 (DINOv2 bloc 12) | 1 236 | 3 164 | 794 | 23 086 | 0,281 | 0,609 | 0,384 | 0,217 | 0,446 | 0,264 |

- **Trajectoire validation (AUC macro) :** 0,7758 (ep. 1) → **0,7901 (ep. 2, meilleur modèle)**, puis ep. 3 : 0,7863, ep. 4 : 0,7773, ep. 5 : 0,7719 et early stopping à l'époque 5 (patience 3). Convergence très rapide, comme en EXP-CV-07/19. Source : `archives/2026_12_14_results_dinov2_phaseb_hybrid/train_dinov2_phaseb_hybrid_full_log.txt` et `evaluate_dinov2_phaseb_hybrid.txt`.
- **Verdict :** **membre compétent conservé** — meilleure AUC macro validation 0,7901 > 0,60, archivage complet, et **meilleur membre unique sur le dataset hybride en AUC macro test** (0,785, quasi à égalité avec EXP-CV-24 à 0,783, qui devance en F1 micro calibré 0,395 contre 0,385). C'est le membre de référence contre lequel l'ensemble EXP-CV-25 est jugé.
- **Artefacts :** `archives/2026_12_14_results_dinov2_phaseb_hybrid/` (`best_model_dinov2_phaseb.pth`, `best_thresholds.json`, `evaluate_dinov2_phaseb_hybrid.txt`, log train complet, ROC, 4 matrices de confusion, barres métriques).

### EXP-CV-24 — Re-baseline DINOv2 4 blocs (config EXP-CV-09) sur `dataset_hybrid` (14/12/2026, complété)

- **Question / hypothèse :** même transition de labels qu'EXP-CV-22/23, pour le second membre DINOv2 et meilleur modèle unique sur les anciens labels (EXP-CV-09 : macro 0,797) : nouvelle baseline « meilleur modèle unique » sous les labels hybrides, et second membre de la moyenne EXP-CV-25.
- **Variable modifiée (une seule vs EXP-CV-09) :** le dataset uniquement (chemin `json_path` vers `data/dataset_hybrid.json` dans `src/train_dinov2_4blocks.py`, corps inchangé). Reste identique : DINOv2 ViT-B/14, tête + blocs 9-12 dégelés, LR 1e-4 constant commun, ASL `gamma_pos=1,0`/`gamma_neg=4,0`/`clip=0,05`, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, augmentations train uniquement, 15 époques max, patience 3 sur AUC macro val, split 42 recalculé (20 classes).
- **Protocole figé avant run :** archivage complet dans `archives/2026_12_14_results_dinov2_4blocks_hybrid/` (modèle, seuils, figures, log train, sortie evaluate).
- **Critères figés avant run :** run valide si meilleure AUC macro validation > 0,60 (garde-fou) et archivage complet ; comparaison primaire interne au dataset hybride. **EXP-CV-25 (prévue, critères figés ici) :** moyenne simple des probabilités d'EXP-CV-23 et EXP-CV-24 (inférence seule, seuils recalibrés sur validation par l'ensemble, membres seuls recalculés même session) — concluante si AUC macro test ≥ meilleur membre unique + 0,005 **et** F1 micro calibré sans chute > 0,01 vs ce membre. ConvNeXt EXP-CV-22 non inclus dans la moyenne.

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-24 | 0,876 | 0,783 | 0,789 | 0,364 | 0,395 | 0,235 | 0,239 |

- **Comptes TP/FP/FN (test, issus du rapport d'ensemble archivé `archives/2026_12_14_results_dinov2_ensemble_hybrid/ensemble_report.txt`, membres recalculés même session)** : 1 414 images de test, 20 genres. Comparaison au membre bloc 12 du même dataset (EXP-CV-23).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-23 (DINOv2 bloc 12, référence dataset hybride) | 1 663 | 5 691 | 367 | 20 559 | 0,226 | 0,819 | 0,354 | 0,151 | 0,477 | 0,217 |
  | Fixe 0,50 | EXP-CV-24 (DINOv2 4 blocs) | 1 577 | 5 063 | 453 | 21 187 | 0,237 | 0,777 | 0,364 | 0,190 | 0,499 | 0,235 |
  | Calibré | EXP-CV-23 (DINOv2 bloc 12, référence dataset hybride) | 1 236 | 3 164 | 794 | 23 086 | 0,281 | 0,609 | 0,384 | 0,217 | 0,446 | 0,264 |
  | Calibré | EXP-CV-24 (DINOv2 4 blocs) | 1 124 | 2 531 | 906 | 23 719 | 0,308 | 0,554 | 0,395 | 0,218 | 0,373 | 0,239 |

- **Trajectoire validation (AUC macro) :** 0,7344 (ep. 1) → 0,7752 (ep. 2) → 0,7729 (ep. 3) → **0,7851 (ep. 4, meilleur modèle)**, puis ep. 5 : 0,7791, ep. 6 : 0,7691, ep. 7 : 0,7734 et early stopping à l'époque 7. Source : `archives/2026_12_14_results_dinov2_4blocks_hybrid/train_dinov2_4blocks_hybrid_full_log.txt` et `evaluate_dinov2_4blocks_hybrid.txt`.
- **Verdict :** **run valide et second membre conservé** — meilleure AUC macro validation 0,7851 > 0,60, archivage complet. Sur le dataset hybride, il est quasi à égalité avec le bloc 12 en AUC macro (0,783 contre 0,785) mais devant en F1 micro calibré (0,395 contre 0,385) : les deux membres sont complémentaires, point de départ de la moyenne EXP-CV-25.
- **Artefacts :** `archives/2026_12_14_results_dinov2_4blocks_hybrid/` (`best_model_dinov2_4blocks.pth`, `best_thresholds.json`, `evaluate_dinov2_4blocks_hybrid.txt`, log train complet, ROC, 4 matrices de confusion, barres métriques).

### EXP-CV-25 — Ensemble hybride : moyenne EXP-CV-23 + EXP-CV-24 (14/12/2026, complété)

- **Question / hypothèse :** sous les labels hybrides par pochette, la moyenne des probabilités des deux DINOv2 ré-entraînés (EXP-CV-23 bloc 12, macro test 0,785 ; EXP-CV-24 4 blocs, macro test 0,783) dépasse-t-elle le meilleur membre seul, comme sur les labels par artiste (EXP-CV-12 : +0,016 macro) ?
- **Variable modifiée (une seule vs EXP-CV-12) :** les membres et le dataset — mêmes protocoles ré-entraînés sur `data/dataset_hybrid.json` (EXP-CV-23/24). Inférence seule : moyenne 0,5/0,5 des probabilités sigmoid, seuils recalibrés sur validation par l'ensemble avec `find_best_thresholds_per_class` (`src/evaluate.py`, protocole inchangé), membres seuls recalculés même session. Seules les chaînes de chemin de `src/ensemble_dinov2.py` (membres, `json_path`, `--out-dir` par défaut) pointent vers les archives hybrides et `data/dataset_hybrid.json` ; corps inchangé. ConvNeXt EXP-CV-22 exclu de la moyenne. Aucun poids modifié, aucun entraînement.
- **Protocole figé avant run :** même split (`random_state=42`) recalculé sur le dataset hybride via `get_dataloaders` ; métriques test complètes (AUC micro/macro/weighted, F1 fixe + calibré micro/macro/weighted/samples, TP/FP/FN/P/R fixe et calibré) pour l'ensemble **et** pour chaque membre seul dans la même session ; sorties : rapport texte, seuils d'ensemble JSON, probabilités val/test NPZ dans l'archive. Durée estimée ~5 min (2 modèles × val+test).
- **Critères figés avant run (repris de l'entrée EXP-CV-24, règles d'ensemble figées) :** concluant si AUC macro test ≥ meilleur membre unique + 0,005 **et** F1 micro calibré sans chute > 0,01 vs ce membre ; équivalence / non concluant sinon, sans modification.

**Résultats (test) :**

| Expérience | AUC micro | AUC macro | AUC weighted | F1 micro fixe | F1 micro cal. | F1 macro fixe | F1 macro cal. |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-25 | 0,887 | 0,799 | 0,803 | 0,372 | 0,425 | 0,223 | 0,271 |

- **Comptes TP/FP/FN (test, issus du rapport d'ensemble archivé `archives/2026_12_14_results_dinov2_ensemble_hybrid/ensemble_report.txt`)** : 1 414 images de test, 20 genres. Comparaison des deux membres et de l'ensemble (même session).

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-23 (bloc 12) | 1 663 | 5 691 | 367 | 20 559 | 0,226 | 0,819 | 0,354 | 0,151 | 0,477 | 0,217 |
  | Fixe 0,50 | EXP-CV-24 (4 blocs) | 1 577 | 5 063 | 453 | 21 187 | 0,237 | 0,777 | 0,364 | 0,190 | 0,499 | 0,235 |
  | Fixe 0,50 | **EXP-CV-25 (ensemble 23+24)** | 1 647 | 5 176 | 383 | 21 074 | **0,241** | 0,811 | **0,372** | 0,154 | 0,484 | 0,223 |
  | Calibré | EXP-CV-23 (bloc 12) | 1 236 | 3 164 | 794 | 23 086 | 0,281 | 0,609 | 0,384 | 0,217 | 0,446 | 0,264 |
  | Calibré | EXP-CV-24 (4 blocs) | 1 124 | 2 531 | 906 | 23 719 | 0,308 | 0,554 | 0,395 | 0,218 | 0,373 | 0,239 |
  | Calibré | **EXP-CV-25 (ensemble 23+24)** | 1 104 | **2 056** | 926 | **24 194** | **0,349** | 0,544 | **0,425** | **0,252** | 0,367 | **0,271** |

- **Résultats détaillés :** inférence seule. **Ensemble test :** AUC micro 0,887 / macro **0,799** / weighted 0,803 ; F1 fixe micro 0,372 / macro 0,223 ; F1 calibré micro **0,425** / macro 0,271. En fixe : TP 1 647, FP 5 176, FN 383, précision micro 0,241, rappel micro 0,811. En calibré : TP 1 104, FP 2 056, FN 926, précision micro 0,349, rappel micro 0,544. Membres seuls recalculés même session : EXP-CV-23 (0,879 / 0,785 / 0,788 ; F1 micro calibré 0,385) et EXP-CV-24 (0,876 / 0,783 / 0,789 ; F1 micro calibré 0,395). Source : `archives/2026_12_14_results_dinov2_ensemble_hybrid/ensemble_report.txt`.
- **Verdict :** **concluant au sens interne au dataset hybride** — AUC macro 0,799 ≥ meilleur membre (EXP-CV-23) + 0,005 (0,790), soit +0,014 ; F1 micro calibré 0,425 ≥ 0,385 du meilleur membre en macro (+0,040), sans chute > 0,01 (et au-dessus aussi d'EXP-CV-24, 0,395). **EXP-CV-25 est la référence interne au dataset hybride.** Elle reste en dessous de la référence globale EXP-CV-17 sur le dataset enrichi (0,817 / 0,436) et juste sous l'ensemble Discogs en macro (0,811), mais au-dessus de ce dernier en F1 micro calibré (0,425 contre 0,408) : **aucun gain net du passage aux labels hybrides** au regard de la référence globale, les définitions de labels et les splits étant par ailleurs différents.
- **Échec notable :** le premier lancement de l'ensemble s'est arrêté sur `NameError: name 'f1_score' is not defined` — l'import avait disparu lors de la refactorisation sklearn du 14/12 alors que les deux impressions de F1 (fixe et calibré) l'utilisaient encore ; ces impressions ont été réécrites avec `precision_recall_fscore_support`. Les valeurs déjà imprimées avant l'arrêt (AUC et comptes de l'ensemble) sont identiques à celles du second lancement, mené au bout. Log du premier essai conservé : `archives/2026_12_14_results_dinov2_ensemble_failed_log.txt`.
- **Artefacts :** `archives/2026_12_14_results_dinov2_ensemble_hybrid/` (`ensemble_report.txt`, `ensemble_report_hybrid.txt`, `ensemble_hybrid_log.txt`, `best_thresholds_ensemble.json`, `probs_ensemble.npz`). Aucun nouveau `.pth` : la référence-ensemble interne hybride est constituée des deux checkpoints archivés EXP-CV-23/24, de leurs seuils propres et des seuils d'ensemble, inférés par `src/ensemble_dinov2.py`.

### Synthèse comparative (test)

| Expérience | Loss / périmètre | AUC micro | AUC macro | AUC weighted | F1 macro fixe | F1 macro cal. | F1 micro fixe | F1 micro cal. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-01 | BCE, full FT (historique) | 0,849 | 0,724 | 0,736 | 0,131 | 0,195 | 0,362 | 0,335 |
| EXP-CV-02 | BCE, dégel partiel (historique) | 0,848 | 0,712 | 0,718 | 0,097 | 0,186 | 0,317 | 0,309 |
| EXP-CV-03 | BCE contrôlée 08/12 (LP→full) | 0,855 | 0,691 | 0,736 | 0,069 | 0,159 | 0,269 | 0,403 |
| EXP-CV-04 | ASL contrôlée 08/12 (référence sans augmentation) | 0,863 | 0,748 | 0,749 | 0,193 | 0,210 | 0,350 | 0,361 |
| EXP-CV-05 | ASL + augmentations légères 09/12 (référence remplacée par EXP-CV-07 le 09/12/2026) | 0,867 | 0,755 | 0,754 | 0,205 | 0,230 | 0,345 | 0,358 |
| EXP-CV-06 | ASL + augmentations, DINOv2-B gelé (phase A) 09/12 | 0,847 | 0,717 | 0,720 | 0,196 | 0,214 | 0,314 | 0,319 |
| EXP-CV-07 | ASL + augmentations, DINOv2-B phase B (bloc 12 dégelé) 09/12 (référence remplacée par EXP-CV-09 le 09/12/2026) | 0,877 | 0,784 | 0,780 | 0,217 | 0,256 | 0,355 | 0,373 |
| EXP-CV-08 | ASL + augmentations, DINOv2-B dégel complet (LR 1e-4) 09/12 — **écartée** | 0,827 | 0,619 | 0,645 | 0,106 | 0,145 | 0,285 | 0,212 |
| EXP-CV-09 | ASL + augmentations, DINOv2-B 4 derniers blocs dégelés 09/12 (meilleur modèle unique ; membre principal de l'ensemble EXP-CV-12) | 0,874 | 0,797 | 0,789 | 0,232 | 0,278 | 0,353 | 0,383 |
| EXP-CV-10 | ASL (`gamma_pos=0`) + augmentations, DINOv2-B 4 blocs 09/12 — **équivalence, écartée le 09/12/2026 (EXP-CV-09 conservée)** | 0,880 | 0,789 | 0,786 | 0,199 | 0,256 | 0,303 | 0,384 |
| EXP-CV-11 | ASL (`gamma_neg=2`) + augmentations, DINOv2-B 4 blocs 09/12 — **non concluante, revert appliqué** | 0,877 | 0,785 | 0,778 | 0,153 | 0,253 | 0,438 | 0,356 |
| EXP-CV-12 | **Ensemble EXP-CV-07 + EXP-CV-09 (moyenne de probabilités) 09/12 (référence validée sur l'ancien dataset_ml, remplacée comme référence globale par EXP-CV-17)** | **0,889** | **0,813** | **0,804** | **0,242** | **0,305** | **0,372** | **0,405** |
| EXP-CV-13 | Ensemble EXP-CV-07+09+05 ConvNeXt (moyenne 1/3) 09/12 — **équivalence vs EXP-CV-12, écartée le 09/12/2026 (ensemble à 2 conservé)** | 0,891 | 0,814 | 0,805 | 0,242 | 0,287 | 0,376 | 0,382 |
| EXP-CV-14 | ASL + augmentations, ConvNeXt-Base full FT (config EXP-CV-05) sur `dataset_ml` enrichi (14 217 pochettes, 25 genres) 10/12 | 0,881 | 0,759 | 0,766 | 0,184 | 0,215 | 0,353 | 0,347 |
| EXP-CV-15 | ASL + augmentations, DINOv2-B bloc 12 dégelé (config EXP-CV-07) sur `dataset_ml` enrichi 10/12 | 0,891 | 0,799 | 0,787 | 0,206 | 0,241 | 0,365 | 0,417 |
| EXP-CV-16 | ASL + augmentations, DINOv2-B 4 blocs dégelés (config EXP-CV-09) sur `dataset_ml` enrichi 10/12 | 0,894 | 0,796 | 0,794 | 0,215 | 0,249 | 0,375 | 0,400 |
| EXP-CV-17 | **Ensemble EXP-CV-15 + EXP-CV-16 (moyenne 0,5/0,5) sur `dataset_ml` enrichi 10/12 — référence globale actuelle** | **0,901** | **0,817** | **0,807** | **0,233** | **0,255** | **0,388** | **0,436** |
| EXP-CV-18 | ASL + augmentations, ConvNeXt-Base full FT (config EXP-CV-05) sur `dataset_discogs_cleaned` (13 033 pochettes, 20 genres) 10/12 | 0,877 | 0,767 | 0,769 | 0,201 | 0,245 | 0,363 | 0,403 |
| EXP-CV-19 | ASL + augmentations, DINOv2-B bloc 12 dégelé (config EXP-CV-07) sur `dataset_discogs_cleaned` 10/12 | 0,881 | 0,801 | 0,783 | 0,211 | 0,233 | 0,354 | 0,398 |
| EXP-CV-20 | ASL + augmentations, DINOv2-B 4 blocs dégelés (config EXP-CV-09) sur `dataset_discogs_cleaned` 10/12 | 0,882 | 0,785 | 0,789 | 0,232 | 0,249 | 0,380 | 0,418 |
| EXP-CV-21 | **Ensemble EXP-CV-19 + EXP-CV-20 (moyenne 0,5/0,5) sur `dataset_discogs_cleaned` 10/12 — référence interne Discogs seulement** | **0,892** | **0,811** | **0,804** | **0,228** | **0,271** | **0,384** | **0,408** |
| EXP-CV-22 | ASL + augmentations, ConvNeXt-Base full FT (config EXP-CV-05) sur `dataset_hybrid` (14 139 pochettes, 20 genres) 14/12 | 0,872 | 0,754 | 0,767 | 0,222 | 0,232 | 0,359 | 0,403 |
| EXP-CV-23 | ASL + augmentations, DINOv2-B bloc 12 dégelé (config EXP-CV-07) sur `dataset_hybrid` 14/12 | 0,879 | 0,785 | 0,788 | 0,217 | 0,263 | 0,354 | 0,385 |
| EXP-CV-24 | ASL + augmentations, DINOv2-B 4 blocs dégelés (config EXP-CV-09) sur `dataset_hybrid` 14/12 | 0,876 | 0,783 | 0,789 | 0,235 | 0,239 | 0,364 | 0,395 |
| EXP-CV-25 | **Ensemble EXP-CV-23 + EXP-CV-24 (moyenne 0,5/0,5) sur `dataset_hybrid` 14/12 — référence interne hybride seulement** | **0,887** | **0,799** | **0,803** | **0,223** | **0,271** | **0,372** | **0,425** |

> Les lignes EXP-CV-14→17 portent sur le `dataset_ml` enrichi (14 217 pochettes, 25 genres, labels par artiste), les lignes EXP-CV-18→21 sur `dataset_discogs_cleaned` (13 033 pochettes, 20 genres, labels par pochette dérivés des styles Discogs) et les lignes EXP-CV-22→25 sur `dataset_hybrid` (14 139 pochettes présentes sur le disque, 20 genres, labels par pochette hybrides Discogs/Metal Archives) : elles ne sont **pas directement comparables** entre elles ni aux lignes EXP-CV-01→13 (ancien `dataset_ml`, 10 645 pochettes, 23 genres), les définitions de labels, les nombres de genres et les splits recalculés étant différents. Comparaisons primaires : internes à chaque définition de labels — sur le dataset enrichi, ConvNeXt 0,759 < 4 blocs 0,796 ≈ bloc 12 0,799 < ensemble 0,817 ; sur le dataset Discogs, ConvNeXt 0,767 < 4 blocs 0,785 < bloc 12 0,801 < ensemble 0,811. Lecture indicative inter-définitions : l'ensemble Discogs (0,811 / F1 micro calibré 0,408) reste en dessous de la référence globale sur dataset enrichi (0,817 / 0,436) — aucun gain net du passage aux labels Discogs par pochette. Les lignes des expériences abandonnées sur une ancienne définition de labels par pochette ont été retirées de ce tableau, avec leurs entrées détaillées du registre. Sur le dataset hybride, la comparaison interne donne ConvNeXt 0,754 < 4 blocs 0,783 ≈ bloc 12 0,785 < ensemble 0,799 ; l'ensemble hybride (F1 micro calibré 0,425) reste sous la référence globale sur dataset enrichi (0,817 / 0,436) et juste sous l'ensemble Discogs en macro (0,811), là encore sans gain net à l'échelle globale.

Lecture : les lignes EXP-01/02 ne sont comparables entre elles qu'avec prudence vis-à-vis d'EXP-03/04 (protocoles historiques non consignés). Le couple contrôlé EXP-03/04 isole l'effet de la loss : gain ASL net, tiré par la macro (genres rares). EXP-CV-05 isole l'effet des augmentations légères vs EXP-CV-04 : gain macro faible (+0,007 AUC, +0,020 F1 macro calibré), critère figé atteint de justesse ; conservée le 09/12/2026 sur revue de littérature [5,8,9] (voir décision dans l'entrée EXP-CV-05), malgré un F1/precision micro en léger recul tiré par la hausse des FP. EXP-CV-06 isole l'effet du backbone (DINOv2 gelé vs ConvNeXt fine-tunée, même pipeline augmenté) : −0,038 AUC macro, verdict intermédiaire (compétitif ≥ 0,70 sans atteindre le remplacement de référence). EXP-CV-07 isole l'effet du dégel du bloc 12 vs EXP-CV-06 gelée, à pipeline constant : **+0,067 AUC macro** (0,784), dépassant la référence EXP-CV-05 de +0,029 et satisfaisant les critères figés de remplacement — **validée le 09/12/2026 : nouvelle référence** (voir verdict EXP-CV-07).

### Échecs et impasses (à ne pas répéter)

- Le dégel complet DINOv2 à LR 1e-4 constant (EXP-CV-08) effondre les features dès l'ep.1 (val 0,53) et ne récupère pas : ne jamais lancer un FT complet de ViT au LR du linear probing sans expérience LR séparée.
- Le réglage fin ASL bilatéral est clos sans gain (EXP-CV-10/11) : `gamma_pos=0` explose les FP à seuil fixe (+2 070), `gamma_neg=2` effondre le rappel fixe (TP −585) ; ne pas retenter ces deux valeurs ni combiner les curseurs sans nouvelle hypothèse — le réglage de référence EXP-CV-09 domine les trois configurations testées en calibré.
- Le dégel partiel seul (EXP-CV-02) ne suffit pas : il est dominé par le full fine-tuning à loss égale.
- La BCE non pondérée à seuil fixe est structurellement aveugle aux genres rares sur ce dataset (EXP-CV-03) : toute comparaison future à seuil fixe doit être doublée de la calibration.

---

## Partie II — Plan d'actions pour la suite (mis à jour le 14/12/2026)

> II.1 (EXP-CV-05, conservée), II.2 (DINOv2 gelé/phase B/4 blocs : EXP-CV-06→09 puis re-baselines 14/15/16, 19/20, 23/24) et II.6 (ensembles EXP-CV-12, 17, 21, 25) sont implémentés ; II.4 est clos sans gain (EXP-CV-10/11) et la note « Étude de l'état de l'art » du 09/12 n'est pas implémentée. Chaque action donne lieu à une entrée EXP-CV-NN (§0) **pré-remplie avant run** avec hypothèse et critère de décision. Règles communes : split `random_state=42` inchangé à définition de labels égale ; référence globale = ensemble EXP-CV-15+EXP-CV-16 (EXP-CV-17, `dataset_ml` enrichi), références internes = EXP-CV-21 (Discogs) et EXP-CV-25 (hybride) ; une variable à la fois ; archivage complet + `evaluate_<run>.txt` ou `ensemble_report.txt` à chaque run ; métrique primaire = AUC macro test, garde-fous = F1 micro calibré et comptes TP/FP/FN (précision micro).

### II.1 — Augmentations légères sur le train uniquement (**priorité 1 — faite : EXP-CV-05, conservée le 09/12/2026**)

- **Justification :** aujourd'hui train/val/test partagent la même pipeline sans augmentation (`src/dataset.py:160-169`). Avec 10 645 images pour 23 classes très déséquilibrées, c'est le levier classique de régularisation [5] : il devrait surtout aider les genres rares, qui sur-apprennent vite.
- **Candidat (intensité volontairement faible, adaptée aux pochettes) :** `RandomResizedCrop` doux (échelle 0,85–1,0), `ColorJitter` faible (luminosité/contraste/saturation ±0,2, teinte ±0,02 — la palette est un signal de genre, on ne la détruit pas), petite affine (translation ±3 %, rotation ±5°, échelle 0,95–1,05) ; éventuellement `TrivialAugmentWide` ou RandAugment (2 ops, magnitude 9) [5] en variante. **Éviter le flip horizontal en première passe** : il dénature logos et typographies, très présents sur les covers — à tester seulement en variante séparée.
- **Mise en œuvre prévue :** séparer `train_transform` / `eval_transform` dans `get_dataloaders()` (`src/dataset.py`) ; val/test inchangés. Point d'infrastructure (08/12/2026, specs machine) : les augmentations PIL risquent de saturer le data-loading à `num_workers=2` actuel (`src/train.py:66`) — passer à 4–6 workers (Ultra 7 / 32 Go largement suffisants) et consigner la valeur retenue dans l'entrée d'expérience ; ce n'est pas une variable du modèle, mais doit rester tracé. Durée estimée du run augmenté : ~35–45 min (voir §II.7).
- **Protocole :** tout le reste identique à EXP-CV-04 (ASL, dégel, 15 époques). Si la courbe val est encore nettement croissante à l'ep. 15, une seconde passe à 20–25 époques sera une expérience séparée.
- **Critère de décision (à figer avant run) :** garder si AUC macro test ≥ 0,748 + 0,005 sans chute du F1 micro calibré > 0,01 ; écarter si l'augmentation trop forte fait chuter la macro (signal de destruction d'indices visuels rares).
- **Issue (09/12/2026) :** EXP-CV-05 réalisée (15 époques, ~28-30 min mesurées) ; critère AUC atteint de justesse (0,755) mais FP en hausse et précision micro en léger recul. Revue de littérature [5,8,9] en faveur de la conservation (généralisation, classement AUC en hausse sur les trois moyennes, F1 macro en hausse) : EXP-CV-05 est alors la référence courante (remplacée depuis par EXP-CV-07 puis EXP-CV-09). La courbe validation encore croissante à l'ep. 15 motive une expérience séparée « passe longue » (20-25 époques, même augmentation) inscrite à la séquence ci-dessous — l'augmentation durcissant la tâche, un horizon court la pénalise [8,9].

### II.2 — Benchmark sur un autre modèle (**priorité 2**, justification par les papiers)

**Modèle retenu : DINOv2 ViT-B/14 (`facebook/dinov2-base`), backbone gelé en première passe.**

- **Pourquoi ce modèle (et pas un autre ConvNeXt) [3,4] :**
  - *Changement de paradigme de pré-entraînement* : DINOv2 (Oquab et al., 2023/2024) est entraîné en **auto-supervisé** sur 142 M d'images curées, sans labels ImageNet [3]. ConvNeXt-Base [1] est supervisé ImageNet-1K. Comparer les deux teste si la difficulté du problème vient du backbone ou de la tâche elle-même (pochettes = texture/palette/typographie/composition, peu d'objets ImageNet).
  - *Preuve de transférabilité en linear probe* : les auteurs montrent que les features DINOv2 atteignent d'excellents résultats avec un simple classifieur linéaire, sans fine-tuning [3] — exactement notre « Niveau 1 » (tête seule, `src/models.py:91-96`). Le test est donc rapide et peu risqué en VRAM (ViT-B/14, 768D, entrée 224).
  - *Architecture différente* (Vision Transformer [4] vs ConvNet [1]) : un écart de performance sera interprétable, pas un simple effet d'échelle.
- **Protocole prévu (phase A, peu coûteuse) :** backbone **gelé**, même tête (Dropout/Linear 512/GELU), même split, ASL, linear probing sur quelques époques avec early stopping AUC macro val ; preprocessing adapté au modèle (redimensionnement 224, normalisation ImageNet — compatible avec l'actuelle). Phase B (dégel des derniers blocs seulement) uniquement si la phase A est compétitive (ex. macro ≥ 0,70).
- **Optimisation autorisée en phase A (08/12/2026) :** le backbone étant gelé, ses embeddings peuvent être **pré-calculés une seule fois** pour les trois splits (10 645 × 768 en fp16 ≈ 16 Mo) et la tête entraînée ensuite en quelques minutes — extraction estimée : quelques minutes, total phase A < 10 min (voir §II.7). **Restriction :** ce cache n'est valide qu'avec le pipeline d'évaluation (sans augmentation) ; **Mise à jour 09/12/2026 :** II.1 a produit un vainqueur conservé (EXP-CV-05). L'entrée EXP-CV-06 doit donc choisir explicitement : (a) cache sans augmentation = benchmark de features vs EXP-CV-04 (non augmenté), rapide ; (b) augmentation à la volée sans cache (~10-20 min estimées) = comparaison directe vs la référence EXP-CV-05 à l'époque (EXP-CV-09 aujourd'hui). Par défaut pour challenger la référence courante, retenir (b) ; (a) reste utile comme lecture « features génériques ».
- **Lecture attendue :** si DINOv2 gelé approche ConvNeXt fine-tunée, les features génériques suffisent et l'effort doit porter sur les données ; s'il est très en-dessous, le fine-tuning domaine-spécifique est le facteur clé — ce qui orienterait II.4.
- **Variante rapide déjà codée (filet de sécurité, pas le benchmark principal) :** ResNet-50 est déjà implémenté comme « Benchmark » (`src/models.py:33-40`, He et al. 2016 [6]) — coût quasi nul, mais son intérêt scientifique est faible : [1] montre déjà que ConvNeXt surpasse ResNet à taille comparable. À n'utiliser que si DINOv2 pose un problème d'intégration.
- **Écarté en première passe :** CLIP [7] — son entraînement image-texte (400 M de paires) est séduisant sémantiquement, mais l'encodeur texte est inutilisé par notre tête et les prompts de genres en anglais introduisent une variable supplémentaire ; candidat ultérieur seulement.

### II.4 — Déséquilibre résiduel (priorité 3, après II.1)

- **Réglage ASL fin :** tester une à une, sur AUC macro val, `gamma_pos` 1,0 → 0 (valeur du papier [2]) et `gamma_neg` 4 → 2 ou 6. Deux à trois runs maximum, critère figé avant le premier.
- **Comparateur déjà codé :** `bce_pos_weight` (pondération sqrt cappée, `src/train.py:13-33,81-84`) — un seul run de contrôle si le temps le permet.
- **Oversampling des genres rares** (échantillonneur pondéré par l'inverse de la fréquence du genre le plus rare de l'item) : seulement en dernier recours — risque de sur-apprentissage par duplication sur des classes à < 150 exemples (Pagan : 49 au total). Pour ces classes, l'augmentation (II.1) est préférable à la duplication.
- **Garde-fou :** ne jamais juger ces réglages au seul F1 à seuil fixe (biaisé par la calibration) — AUC macro + F1 macro calibré.

### II.5 — Seuils et métriques (priorité 4, post-modèle)

- Conserver la calibration sur validation (`src/evaluate.py:89-125`). Piste mineure : lisser les seuils des classes à très faible support val (peu de positifs → seuil bruité) par un plancher/plafond ou un a priori. Gain attendu faible sur l'AUC (qui est seuil-indépendante) ; à ne traiter qu'une fois le modèle figé.

### II.6 — Options différées (seulement si II.1 ou II.2 montrent un gain)

- Résolution d'entrée 320/384 (détails fins des pochettes) — **sur la machine du projet (RTX 5070 Laptop, 8 Go)** : 320 ≈ ×2,04 de calcul/surface (batch réduit + accumulation, run ~50 min estimé, VRAM limite) ; 384 ≈ ×2,94 (run > 1 h estimé, risque OOM) — déconseillé en « temps raisonnable », 320 seulement si II.1 ou II.2 ont déjà validé un gain.
- Mixup/CutMix multi-label (les vecteurs multi-hot se mélangent naturellement) dans la boucle d'entraînement — surcoût GPU négligeable (< 5 %), faisable.
- Backbone plus grand (ConvNeXt-Large) ou ensemble de modèles EXP-CV-04 + benchmark II.2. **Large en full fine-tuning batch 32 : non recommandé sur 8 Go** (réduire le batch + accumulation → run long, bénéfice incertain) ; l'ensemble, lui, ne coûte que de l'inférence.

### Séquence proposée et budget

| Étape | Action | Runs estimés | Durée estimée (machine du projet, §II.7) | Condition de passage |
|---|---|---|---|---|
| 0 | Archéologie git sur EXP-CV-01/02 (retrouver époques/LR exacts si possible) + compléter ce cahier | 0 | — | — |
| 1 | II.1 Augmentations légères (ASL) — **fait (EXP-CV-05, conservé)** | 1 | ~28-30 min mesurées (+ évaluation) | Atteint : macro 0,755 ≥ 0,753 ; conservé sur revue littérature [5,8,9] |
| 2 | II.2 DINOv2-B gelé (ASL), phase A — vs EXP-CV-05 si (b), vs EXP-CV-04 si (a) | 1 (rapide) | ~10–20 min en boucle ; < 10 min avec cache d'embeddings | Phase B seulement si macro ≥ 0,70 |
| 3 | II.1bis Passe longue augmentée 20-25 époques (expérience séparée, même pipeline EXP-CV-05) | 1 | ~40–50 min | Garder si macro test > 0,755 sans chute F1 micro cal. > 0,01 ni hausse FP incompatible avec la précision micro |
| 4 | II.4 Réglage ASL fin (1–2 variantes, sur la référence alors courante) | 1–2 | ~28-30 min l'unité | Garder si macro val puis test ≥ référence |
| — | Séquence initiale au 09/12/2026 (re-baselines EXP-CV-14→25 réalisés depuis) | **3–4 runs estimés à l'époque** | **~2 h 10–2 h 40 de calcul séquentiel estimés**, hors UMAP | Chaque run : entrée EXP-CV-NN avant/après + analyse TP/FP/FN |

Chaque étape est indépendante : si une étape échoue (critère non atteint), on revient à la référence précédente et on le consigne comme échec documenté. Les estimations de ce tableau sont conservées à titre historique ; les runs réels sont consignés au registre §2 (EXP-CV-14→25).

### II.7 — Faisabilité sur la machine du projet (évaluation du 08/12/2026)

- **Machine :** Intel Core Ultra 7 255HX, 32 Go RAM, **NVIDIA RTX 5070 Laptop GPU (8 Go)**, ~663 Go libres. Le facteur limitant est la **VRAM (8 Go)** ; CPU/RAM/stockage ne sont pas contraignants pour ce plan.
- **Référence mesurée (pas estimée) :** sur les logs archivés EXP-CV-03/04, époque linear probing ~65–86 s et époque full fine-tuning ~105–109 s, soit ~25 min de train pour 15 époques ; le batch 32 en ConvNeXt-Base full fine-tuning tient déjà en 8 Go (plusieurs runs effectués sur cette machine). **Toutes les durées ci-dessous non mesurées sont des estimations dérivées de cette référence** (scaling surface d'image, forward-only si backbone gelé…) : elles seront remplacées par les durées mesurées dans les entrées EXP-CV-NN correspondantes.
- **Stockage :** ~0,35 Go d'archive par run (modèle 336 Mo + figures) — 4 runs ≈ 1,5 Go, négligeable sur l'espace libre.

| Action | VRAM 8 Go | Durée estimée/run | Verdict |
|---|---|---|---|
| II.1 Augmentations légères | Oui, inchangée | ~35–45 min | Faisable ; monter `num_workers` à 4–6 (sinon data-loading goulot). RandAugment lourd : ~50 min, déconseillé en première passe |
| II.2 DINOv2 ViT-B/14 **gelé** | Oui, aisément (forward seul) | ~10–20 min ; < 10 min avec cache d'embeddings (~16 Mo) | Très faisable — cache valide seulement sans augmentation (voir II.2) |
| II.2bis DINOv2 ViT-L/14 gelé | Limite en batch 32 ; batch 16 possible | Extraction ~10 min estimée | Possible mais inutile : le B suffit comme benchmark |
| II.4 ASL fin / `bce_pos_weight` | Oui, inchangée | ~28 min (surcoût nul) | Faisable |
| Mixup/CutMix (II.6) | Oui | + < 5 % | Faisable |
| ResNet-50 gelé ou fine-tuné (fallback II.2) | Oui, largement | < 10 min | Trivial ; intérêt scientifique faible |
| CLIP ViT-B/32 ou B/16 **gelé** | Oui | ~10–25 min | Faisable si candidat ultérieur ; fine-tuning complet du CLIP : non |
| Résolution 320 | Limite (batch réduit + accumulation, surface ×2,04) | ~50 min | Seulement après gain validé en II.1–II.2 |
| Résolution 384 | Risque OOM (×2,94) | > 1 h | Pas en temps raisonnable sur 8 Go |
| ConvNeXt-Large full fine-tuning | Non en batch 32 ; batch 8/16 + accumulation | ~60–90 min | Déconseillé (VRAM + ROI incertain) ; Large **gelé** en linear probe resterait jouable |
| Ensemble de modèles | Oui (inférence seule, ~2 min) | — | Côté machine ; le coût est en code, pas en calcul |

- **Budget restant du plan au 09/12/2026 (II.2 + II.1bis + II.4) : ~2 h 10–2 h 40 de calcul séquentiel**, hors génération UMAP (II.1 est fait : ~28-30 min mesurées, contre 35-45 min estimées).
- **Bonnes pratiques machine :** (1) ne générer les UMAP que pour les configurations finalistes — la projection (seed ⇒ mono-thread CPU) est le poste lent des runs actuels ; (2) prévoir des pauses entre runs longs : aucune throttling marquée n'est visible sur les logs de 25 min (époques stables 105–109 s jusqu'à la fin), mais ~2 h 15 en continu sur un GPU laptop peut dégrader les horloges et fausser les comparaisons de durée (pas les métriques).

---

### Note du 09/12/2026 — Étude de l'état de l'art et plan révisé proposé (non implémenté)

Une étude ciblée sur les plafonds constatés a été menée le 09/12/2026, **sans aucun run ni modification de code**. Conclusion de cadrage : les réglages ASL (EXP-CV-10/11) et les seuils ne déplacent que le point de fonctionnement ; l'ensemble (EXP-CV-12) a réellement amélioré le classement (+0,016 de macro) mais ses membres actuels sont épuisés (EXP-CV-13) ; le moteur de gains a été l'adaptation du backbone (gelé 0,717 → 1 bloc 0,784 → 4 blocs 0,797), avec l'échec du dégel complet (EXP-CV-08) confondu avec un LR uniforme — facteur non tranché. Leviers identifiés, par espérance décroissante :

1. **Tête multi-label à requêtes (Query2Label [10] / ML-Decoder [11])** — aujourd'hui un seul vecteur CLS (768D) alimente un MLP partagé ; chaque genre interrogerait les patch tokens par attention croisée et les requêtes modéliseraient les co-occurrences de genres. État de l'art des têtes multi-label sur MS-COCO, jamais testé ici. Commencer petit (2 couches, d=256, dropout), backbone gelé d'abord.
2. **Screening de backbones récents en features gelées** (extraction cache unique, même tête) : DINOv3 [12] (successeur de DINOv2, accès/licence des checkpoints à vérifier avant tout), DINOv2 ViT-L/14 (même paradigme, +1024D CLS ; gains L vs B modestes mais réels dans [3]), SigLIP 2 (information différente, plutôt candidat membre d'ensemble). Piège consigné : le gelé DINOv2-B (0,717) était moins bon que ConvNeXt fine-tunée (0,755) — le screening élimine, il ne couronne pas.
3. **Dégel complet avec recette ViT standard (LLRD)** [13] : LR décroissant par bloc (backbone 1e-5–3e-5, tête 1e-4), warmup + cosine — rejoue proprement EXP-CV-08 en séparant profondeur et LR. Critère d'arrêt rapide : val époque 1 non effondrée.
4. **Résolution d'entrée 320–384 testée en gelé d'abord** : à 224 (256 tokens de 14 px), la typographie des pochettes est illisible ; le gain ImageNet de la résolution est faible (~+0,2 pt à 448 [3]) mais l'hypothèse « texte/logo » est spécifique aux covers. Test gelé en 384 (quelques minutes) avant tout investissement en entraînement (budget §II.7 inchangé).
5. **Second étage de co-occurrence** sur probabilités archivées (régression par genre sur les 23 probabilités prédites, hors-échantillon) : gain attendu faible, coût quasi nul, partiellement couvert par le levier 1.
6. **À arrêter / finition seulement** : réglages ASL supplémentaires (budget II.4 clos), pondérations d'ensemble sur les checkpoints actuels (plafond EXP-CV-13), lissage des seuils II.5 (F1 seulement, en finition une fois le modèle figé), passe longue sans changement de recette.

**Séquence proposée :** (0) diagnostics — co-occurrences, corrélation d'erreurs entre membres, genres faibles persistants ; (1) screening gelé multi-backbones/résolutions (garder ≥ 0,72 macro gelée) ; (2) tête Q2L/ML-Decoder sur le meilleur gelé ; (3) adaptation (dégel partiel/complet LLRD) sur le gagnant ; (4) reconstruction d'ensemble par le double filtre de la décision EXP-CV-12 ; (5) finition II.5. **Recadrage prioritaire du 09/12/2026 :** l'arrivée annoncée des genres par pochette (voir §1) doit passer **avant** les étapes 1–3 — screening et nouvelles têtes n'ont de sens que sur la définition de labels définitive, sous peine de ré-entraîner deux fois ; à défaut, les étapes 0–1 peuvent servir de répétition à faible coût.

---

## Références (vérifiées)

1. Liu, Z. et al. — *A ConvNet for the 2020s*, CVPR 2022. ConvNeXt-Base : `facebook/convnext-base-224`. <https://arxiv.org/abs/2201.03545>
2. Ridnik, T. et al. — *Asymmetric Loss for Multi-Label Classification*, ICCV 2021. Réglages papier : `γ−=4, γ+=0, m=0,05`. <https://arxiv.org/abs/2009.14119>
3. Oquab, M. et al. — *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024 (arXiv 2023). Features utilisables en linear probe sans fine-tuning, sur 142 M d'images curées. <https://arxiv.org/abs/2304.07193>
4. Dosovitskiy, A. et al. — *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021 (architecture ViT de DINOv2). <https://arxiv.org/abs/2010.11929>
5. Cubuk, E. D. et al. — *RandAugment: Practical Automated Data Augmentation with a Reduced Search Space*, NeurIPS 2020. <https://arxiv.org/abs/1909.13719>
6. He, K. et al. — *Deep Residual Learning for Image Recognition*, CVPR 2016 (ResNet-50, benchmark déjà codé). <https://arxiv.org/abs/1512.03385>
7. Radford, A. et al. — *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021 (CLIP, écarté en première passe — voir §II.2). <https://arxiv.org/abs/2103.00020>
8. Shorten, C. & Khoshgoftaar, T. M. — *A Survey on Image Data Augmentation for Deep Learning*, Journal of Big Data 6:60, 2019. Augmentation comme réponse « côté données » au surapprentissage sur jeux limités ; transformations géométriques et chromatiques, sécurité (préservation du label) dépendante du domaine — une transformation chromatique peut détruire un signal couleur. <https://doi.org/10.1186/s40537-019-0197-0>
9. Li, J., Pan, J., Toh, K.-C. & Zhou, P. — *Towards Understanding Why Data Augmentation Improves Generalization*, arXiv:2502.08940, 2025. Crop aléatoire et jitter chromatique : retrait partiel de traits sémantiques + mélange de traits, tâche durcie, traits plus robustes. <https://arxiv.org/abs/2502.08940>
10. Liu, S. et al. — *Query2Label: A Simple Transformer Way to Multi-Label Classification*, arXiv:2107.10834, 2021. Décodeur transformer à requêtes de labels interrogeant les patch tokens. <https://arxiv.org/abs/2107.10834>
11. Ridnik, T. et al. — *ML-Decoder: Scalable and Versatile Multi-Label Classification*, WACV 2023 (arXiv:2111.12933). Tête multi-label à requêtes par classe, état de l'art MS-COCO. <https://arxiv.org/abs/2111.12933>
12. Meta AI — *DINOv3*, arXiv:2508.10104, août 2025. Successeur de DINOv2, features denses et classification supérieures à taille comparable (accès/licence des checkpoints à vérifier avant usage). <https://arxiv.org/abs/2508.10104>
13. Recettes standard de fine-tuning ViT : layer-wise LR decay, warmup + cosine, augmentations type RandAugment/Mixup (à référencer précisément avant implémentation du levier 3).

---

*Version du 14/12/2026. Suite de références sur l'ancien `dataset_ml` : EXP-CV-05 (II.1) → EXP-CV-07 (phase B, 0,784, tag `v1.2-cv-dinov2-phaseb-exp07`) → EXP-CV-09 (4 blocs, 0,797, tag `v1.3-cv-dinov2-4blocks-exp09`) → EXP-CV-12 (ensemble 07+09, 0,813 / 0,405, tag `v1.4-cv-ensemble-exp12`), validée le 09/12/2026 ; EXP-CV-13 (extension à 3 avec ConvNeXt 05) : équivalence (0,814 / 0,382), écartée. EXP-CV-08 (dégel complet LR 1e-4) : échec franc (0,619), non retenue ; EXP-CV-10 (`gamma_pos=0`) et EXP-CV-11 (`gamma_neg=2`) : budget II.4 clos sans gain. Re-baselines du 10/12/2026 : EXP-CV-14→17 sur `dataset_ml` enrichi (14 217 pochettes, 25 genres, labels par artiste) — **référence globale : ensemble EXP-CV-17 (0,817 / 0,436)** ; EXP-CV-18→21 sur `dataset_discogs_cleaned` (13 033 pochettes, 20 genres, labels par pochette Discogs) — référence interne : EXP-CV-21 (0,811 / 0,408). Re-baselines du 14/12/2026 : EXP-CV-22→25 sur `dataset_hybrid` (14 139 pochettes présentes, 20 genres, labels hybrides Discogs/Metal Archives) — référence interne : EXP-CV-25 (0,799 / 0,425), sous la référence globale EXP-CV-17 en macro et F1 micro calibré. Les ensembles ne sont pas directement comparables entre eux (définitions de labels et splits différents). Étude de l'état de l'art du 09/12/2026 consignée en fin de Partie II (tête Q2L/ML-Decoder, screening DINOv3/ViT-L/SigLIP 2, dégel complet LLRD, résolution gelée) — non implémentée.*
