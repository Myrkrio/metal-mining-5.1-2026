# Cahier de recherche — Classification multi-label de pochettes (CV)

> **Projet :** PAO Metal Mining (INSA Rouen) — classification multi-label de pochettes d'albums metal par genre (`src/`, ConvNeXt).
> **Créé le :** 8 décembre 2026.
> **Modèle de référence actuel :** `results/best_model.pth` = run DINOv2 4 derniers blocs dégelés du 09/12/2026 (voir EXP-CV-09, validée par l'auteur le 09/12/2026 ; EXP-CV-07 reste archivée comme référence précédente).
> **Statut :** document vivant. Partie I = journal des expériences (rétrospectif + futures entrées). Partie II = plan d'actions (non implémenté à ce jour).

---

## 0. Mode d'emploi (conventions du cahier)

Ce document suit le format classique d'un **cahier de laboratoire / journal d'expériences** en ML :

1. **Une expérience = une entrée datée**, rédigée *avant* le run (hypothèse + protocole figé + critères de décision), puis complétée *après* le run (résultats + verdict). On ne réécrit jamais une entrée passée : on ajoute un correctif daté si nécessaire.
2. **Une seule variable modifiée à la fois** par rapport à la référence courante, sauf justification explicite dans l'entrée.
3. **Distinguer trois niveaux d'information** dans chaque entrée :
   - *Fait observé* (mesuré, archivé) ;
   - *Interprétation* (lecture de l'auteur) ;
   - *À vérifier* (point non confirmé dans les archives).
4. **Traçabilité obligatoire** : chaque résultat renvoie à un dossier d'archives contenant au minimum `best_model.pth`, `best_thresholds.json`, les figures d'évaluation (`roc_auc_metric.png`, matrices de confusion, barres métriques), les UMAP, et le **log complet d'entraînement** (`train_*_full_log.txt`). Le hash SHA-256 (12 premiers caractères) du modèle est consigné dans l'entrée.
5. **Métriques primaires** (comparaison entre runs) : AUC-ROC **macro** sur le test (pénalise l'oubli des genres rares) et F1 **macro** (seuil fixe 0.50 et seuils calibrés). Métriques secondaires : AUC micro/weighted, F1 micro/samples/weighted calibrés (garde-fou : ne pas dégrader les genres fréquents).
6. **Split figé** : la répartition train/val/test est déterministe (`random_state=42`, voir §1). Elle ne change pas entre expériences, sinon les comparaisons sont invalides.
7. **Graines d'entraînement** (décision du 08/12/2026) : pas de seed global fixé dans `src/train.py`. Le split étant figé et val/test étant parcourus intégralement (`shuffle=False`), la variabilité résiduelle (ordre des batches train, init de la tête) est acceptée et considérée comme faible devant les écarts observés. Conséquence assumée : un run n'est pas reproductible au chiffre près ; les conclusions doivent reposer sur des écarts larges et cohérents, pas sur des différences de ±0.002.

### Gabarit d'entrée (à copier pour chaque future expérience)

```markdown
### EXP-CV-NN — Titre court (JJ/MM/AAAA)

- **Question / hypothèse :** …
- **Variable modifiée (une seule) :** … vs référence EXP-CV-XX
- **Protocole figé avant run :** modèle/backbone, loss (+ hyperparamètres), dégel,
  LR/scheduler, epochs/patience, batch, AMP, augmentations, split (inchangé : seed 42)
- **Critère de décision (avant run) :** ex. « garder si AUC macro test ≥ référence + 0,005 »
- **Résultats :** AUC val (meilleure époque), AUC test micro/macro/weighted,
  F1 (0.50 / calibré) micro/macro/weighted/samples
- **Artefacts :** `archives/<dossier>/` — modèle (hash …), seuils, figures, log
- **Verdict :** garder / écarter / à confirmer — justification en une phrase
- **Échec notable éventuel :** …
```

---

## 1. Protocole commun (fixe pour toutes les expériences ci-dessous)

| Élément | Valeur | Source dans le code |
|---|---|---|
| Dataset | `data/dataset_ml.json` — 10 645 pochettes, **23 genres**, multi-label (4 768 items portent ≥ 2 genres) | `results/balance_analysis.json` |
| Déséquilibre | ratio max/min = **74,1×** (Death : 3 629 vs Pagan : 49) | `results/balance_analysis.json` |
| Split | ~80/10/10 stratifié multi-label (`MultilabelStratifiedShuffleSplit`, repli `train_test_split`), `random_state=42` | `src/dataset.py:53,60,64,158` |
| Prétraitement éval | `SquarePad` → `Resize(224,224)` → `ToTensor` → `Normalize` ImageNet — **identique train/val/test, aucune augmentation à ce jour** | `src/dataset.py:160-169` |
| Backbone | `facebook/convnext-base-224` (ConvNeXt-Base, embeddings 1024D) [1] | `src/models.py:17-23` |
| Tête | `Dropout(0,3) → Linear(1024→512) → GELU → Dropout(0,3) → Linear(512→23)` | `src/models.py:49-55` |
| Optimiseur | AdamW, `weight_decay=1e-2` ; batch 32 ; AMP bfloat16 sur CUDA | `src/train.py:34-39,46,109` |
| Matériel (08/12/2026) | Intel Core Ultra 7 255HX, 32 Go RAM, **RTX 5070 Laptop 8 Go**, ~663 Go libres sur 954 Go. Le facteur limitant est la VRAM (8 Go), pas le CPU/RAM | specs machine fournies par l'auteur |
| Temps de référence mesuré | Époque linear probing ~65–86 s, époque full fine-tuning ~105–109 s ; train 15 époques ~25 min/run (hors validation/évaluation) | logs `archives/2026_12_08_results_bce|asymmetricloss/train_*_full_log.txt` |
| Sélection modèle | early stopping (patience 3) sur **AUC macro validation** ; sauvegarde du meilleur | `src/train.py:48,143-162` |
| Seuils de décision | fixe 0,50 vs **calibrés par genre sur la validation** (grille 0,10–0,80, pas 0,02, `min_pos=3`, défaut 0,50) | `src/evaluate.py:89-125,355-363` |
| Évaluation | AUC micro/macro/weighted ; F1 micro/macro/weighted/samples (fixe + calibré) ; matrices de confusion multi-label | `src/evaluate.py` |

*Mise à jour 09/12/2026 (cohérence) : le tableau ci-dessus décrit le protocole des expériences ConvNeXt EXP-CV-03 à 05. La référence courante EXP-CV-09 utilise DINOv2 ViT-B/14 (768D, tête inchangée) avec les blocs 9-12 dégelés — voir son entrée au registre.*

**Distribution des genres (total dataset, `balance_analysis.json`)** — classes critiques : Pagan 49, Nu 58, Industrial 89, Post 100, Avant-Garde 124, Viking 133, Stoner 144 (les 7 genres < 150 exemples ont ~10 % de cet effectif en test, soit quelques unités à une quinzaine : leurs AUC/F1 sont intrinsèquement bruités). À l'autre extrême : Death 3 629, Black 2 529, Power 1 538, Heavy 1 396, Thrash 1 307.

**Limites connues du protocole :**

- 1 run par configuration dans les comparaisons contrôlées (pas de moyenne multi-seeds) — d'où la règle « écarts larges seulement » du §0.
- La calibration des seuils et la sélection du modèle utilisent **le même split de validation** : les seuils sont légèrement optimistes ; le test reste non vu, donc les métriques test restent honnêtes.
- Les fichiers d'archives des expériences historiques ne contiennent pas de log texte d'évaluation : les tableaux par genre des runs du 08/12 proviennent de la sortie console `evaluate.py`, dont seules les figures sont archivées. À corriger à l'avenir : archiver la sortie console d'évaluation (`evaluate_<run>.txt`) à chaque run.

---

## 2. Registre des expériences

> **Note de retrait (08/12/2026) — expériences LR/scheduler antérieures : non retrouvées, non retenues.**
> Les essais initiaux de réglage du LR et de scheduler évoqués sont introuvables dans les archives et non documentés. Décision de l'auteur : faire **comme si ce travail n'avait jamais été fait**. Aucune expérience de scheduler n'a été réalisée dans celui-ci. Le réglage fin de la loss et l'éventuel scheduler restent donc à expérimenter sous ASL, une configuration à la fois, selon §II.4 et §II.6 — chaque essai devant faire l'objet d'une entrée EXP-CV-NN pré-remplie avant run. Si des traces antérieures sont un jour retrouvées (git, logs), elles feront l’objet d’une entrée rétrospective datée séparée, sans réécrire celle-ci.

### EXP-CV-01 — Full fine-tuning, BCE (expérience historique n°1)

| Paramètre | Valeur |
|---|---|
| Architecture | ConvNeXt-Base (`facebook/convnext-base-224`, 1024D) |
| Périmètre | Backbone complet + tête (full fine-tuning) |
| Loss | `BCEWithLogitsLoss` |
| AMP | bfloat16 sur CUDA |
| Seuils | fixe 0,50 vs calibrés sur val (0,10–0,80, pas 0,02, `min_pos=3`) |

| Métrique (test) | Valeur |
|---|---|
| AUC-ROC micro / macro / weighted | 0,849 / **0,724** / 0,736 |
| F1 micro (0,50 / calibré) | 0,362 / 0,335 |
| F1 macro (0,50 / calibré) | 0,131 / 0,195 |
| F1 weighted (0,50 / calibré) | 0,318 / 0,381 |

- **Artefacts :** `archives/full-fine-tuned/` (`best_model.pth` hash `c3a00ef3b7e8…`, `best_thresholds_full_fined_tune.json`, `roc_auc_metric_full_fined_tune.png`, matrices de confusion, barres métriques, UMAP 3D HTML).
- **Source des chiffres :** tableau fourni par l'auteur le 08/12/2026 ; les seuils et le modèle sont présents et vérifiables dans l'archive, mais aucun log d'entraînement/évaluation n'y est joint (**à vérifier** : config exacte — époques, LR, moment du dégel — non consignée).
- **Verdict (rétrospectif) :** meilleure des deux expériences historiques BCE.

### EXP-CV-02 — Dégel partiel, BCE (expérience historique n°2)

Même protocole qu'EXP-CV-01, sauf périmètre : **derniers blocs du backbone + tête** uniquement.

| Métrique (test) | Valeur |
|---|---|
| AUC-ROC micro / macro / weighted | 0,848 / 0,712 / 0,718 |
| F1 micro (0,50 / calibré) | 0,317 / 0,309 |
| F1 macro (0,50 / calibré) | 0,097 / 0,186 |
| F1 weighted (0,50 / calibré) | 0,270 / 0,366 |

- **Artefacts :** `archives/degel-partiel/` (`best_model.pth` hash `eb6ef065be4c…`, `best_thresholds_degel_partiel.json`, ROC, matrices, barres, UMAP 3D HTML). Mêmes réserves de traçabilité qu'EXP-CV-01.
- **Comparaison EXP-01 vs EXP-02 (deltas, full − partiel) :** AUC micro +0,001 ; macro +0,012 ; weighted +0,018 ; F1 micro +0,045 (fixe) / +0,026 (cal.) ; F1 macro +0,034 / +0,009 ; F1 weighted +0,048 / +0,015.
- **Interprétation :** le full fine-tuning domine le dégel partiel sur **toutes** les métriques, mais l'écart d'AUC micro est négligeable (+0,001) et l'écart macro modeste (+0,012) ; les écarts F1 à seuil fixe sont plus marqués. La calibration résorbe une partie de l'écart (≈ +0,009 en F1 macro calibré) sans l'inverser. Conclusion retenue : garder le dégel complet comme périmètre de référence.

### EXP-CV-03 — BCE contrôlée du 08/12/2026 (reproduction à protocole identique à EXP-CV-04)

- **But :** fournir la baseline BCE *strictement comparable* à ASL — même split, même tête, même séquence de dégel, mêmes époques.
- **Protocole :** linear probing époques 1–3 (LR 1e-4, tête seule), dégel complet début époque 4 (LR 5e-6), 15 époques max, patience 3, batch 32, AdamW (`weight_decay=1e-2`), AMP bfloat16 (`src/train.py:46-100`).
- **Trajectoire validation (AUC macro)** : 0,5763 (ep. 1) → 0,6673 (ep. 5) → 0,6996 (ep. 10) → **0,7105 (ep. 15, meilleur modèle)** — courbe encore croissante en fin d'entraînement. *Source : `archives/2026_12_08_results_bce/train_bce_full_log.txt`.*
- **Test :** AUC micro 0,855 / macro 0,691 / weighted 0,736 ; F1 fixe micro 0,269 / macro 0,069 ; F1 calibré micro 0,403 / macro 0,159 / weighted 0,369 / samples 0,398.
- **Artefacts :** `archives/2026_12_08_results_bce/` (modèle hash `21ff7ba4551b…`, seuils, ROC, 4 matrices, barres, UMAP 2D/3D, log complet).
- **Constat :** à seuil fixe 0,50, la BCE ne prédit positivement que 4 genres sur 23 (Black, Death, Heavy, Power, F1 > 0) ; ses seuils calibrés restent au défaut 0,50 pour 10 genres rares. La calibration relève les genres fréquents (F1 micro calibré 0,403, le meilleur des runs contrôlés) mais pas les rares.
- **Écart vs EXP-CV-01 (macro 0,724 → 0,691) :** protocole historique exact inconnu (cf. EXP-CV-01) + absence de seed train ; ne pas attribuer cet écart à une seule cause.

### EXP-CV-04 — AsymmetricLoss du 08/12/2026 (référence sans augmentation ; remplacée par EXP-CV-05 le 09/12/2026)

- **Hypothèse :** sur un dataset multi-label déséquilibré 74×, traiter positifs et négatifs asymétriquement (focalisation sur les négatifs difficiles, décalage de probabilité des négatifs faciles) améliore les genres rares sans dégrader les fréquents [2].
- **Variable modifiée :** loss uniquement — `AsymmetricLoss(gamma_pos=1, gamma_neg=4, clip=0,05)` (`src/train.py:56-80`) vs BCE d'EXP-CV-03. Tout le reste est identique.
- **Trajectoire validation (AUC macro)** : 0,6695 (ep. 1) → 0,7244 (ep. 5) → 0,7390 (ep. 10) → **0,7428 (ep. 15, meilleur modèle)**. *Source : `archives/2026_12_08_results_asymmetricloss/train_asymmetric_full_log.txt`.*
- **Test :** AUC micro 0,863 / macro 0,748 / weighted 0,749 ; F1 fixe micro 0,350 / macro 0,193 / weighted 0,357 ; F1 calibré micro 0,361 / macro 0,210 / weighted 0,393 / samples 0,363. Précision/rappel (recalculés le 09/12/2026 depuis le modèle et les seuils archivés, cf. analyse EXP-CV-05 ci-dessous) : fixe — micro P 0,228 / R 0,750, macro P 0,145 / R 0,414 ; calibré — micro P 0,274 / R 0,524, macro P 0,179 / R 0,346.
- **Artefacts :** `archives/2026_12_08_results_asymmetricloss/` (modèle hash `daa8be4e87ba…` — **identique à `results/best_model.pth`**, vérifié le 08/12 ; seuils, ROC, 4 matrices, barres, UMAP 2D/3D, log complet).
- **Lecture par genre (test, sortie `evaluate.py` du 08/12) :** gains d'AUC concentrés sur les genres rares — Pagan 0,617 (BCE 0,308), Viking 0,821 (0,565), Deathcore 0,805 (0,688), Post 0,832 (0,740), Avant-Garde 0,700 (0,607), Speed 0,778 (0,682). À seuil fixe, 17 genres sur 23 reçoivent des prédictions positives (contre 4 en BCE).
- **Verdict :** ASL retenue comme perte de référence. Avantage mesuré vs BCE contrôlée : AUC macro **+0,057**, F1 macro fixe **+0,124**, F1 macro calibré +0,051 ; seul le F1 micro/samples calibré recule (−0,042 / −0,035), porté par les genres fréquents. Écart large et cohérent par genre, donc retenu malgré l'absence de seed train et de réplication multi-seeds.
- **Note papier :** Ridnik et al. [2] utilisent `γ−=4, γ+=0, m=0,05` sur leurs benchmarks principaux ; notre `gamma_pos=1,0` s'en écarte — c'est un réglage à explorer (§II.4), pas une erreur.

### EXP-CV-05 — Augmentations légères train uniquement, ASL (09/12/2026)

- **Question / hypothèse :** des augmentations légères adaptées aux pochettes, appliquées au seul train, régularisent le modèle (10 645 images, 23 classes très déséquilibrées) et améliorent les genres rares, sans détruire les indices visuels (palette, typographie).
- **Variable modifiée (une seule) :** pipeline de transformation du train — `train_transform` séparée de `eval_transform` (val/test inchangés) dans `get_dataloaders()` (`src/dataset.py`) vs EXP-CV-04. Infrastructure associée tracée (non variable du modèle) : `num_workers` du loader train 2 -> 4 (`src/train.py`) pour absorber le coût PIL des augmentations.
- **Protocole figé avant run :** ConvNeXt-Base + tête inchangée, ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), linear probing époques 1-3 (LR 1e-4) puis dégel complet époque 4 (LR 5e-6), 15 époques max, patience 3, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16. Split inchangé (`random_state=42`). Augmentations train (PIL, avant `ToTensor`) : `SquarePad` -> `RandomResizedCrop(224, scale=(0,85, 1,0))` -> `ColorJitter(brightness=0,2, contrast=0,2, saturation=0,2, hue=0,02)` -> `RandomAffine(degrees=5, translate=(0,03, 0,03), scale=(0,95, 1,05))` -> `ToTensor` -> `Normalize` ImageNet. Pas de flip horizontal (logos/typographies préservés). Durée estimée : ~35-45 min de train.
- **Critère de décision (figé avant run) :** **concluant** si AUC macro test >= 0,753 (0,748 + 0,005) **et** F1 micro calibré >= 0,351 (chute max 0,01 vs EXP-CV-04) : dans ce cas, arrêt pour validation de l'auteur avant tout commit de la configuration. **Non concluant** sinon : revert du code d'augmentation (retour à la configuration EXP-CV-04, la plus fonctionnelle) et passage automatique à l'étape suivante du plan (§II.2 DINOv2).
- **Résultats :** 15/15 époques, sans early stopping. Trajectoire validation (AUC macro) : 0,6630 (ep. 1) → 0,7028 (ep. 3) → 0,7263 (ep. 5) → 0,7473 (ep. 10) → **0,7544 (ep. 15, meilleur modèle)** ; courbe encore croissante en fin de run sur le val. Durée train ~28-30 min (somme des elapsed tqdm par époque ; pas d'horodatage mural consigné). Test : AUC micro 0,867 / macro **0,755** / weighted 0,754 ; F1 fixe micro 0,345 / macro 0,205 / weighted 0,352 / samples 0,352 ; F1 calibré micro **0,358** / macro 0,230 / weighted 0,402 / samples 0,362. Deltas vs EXP-CV-04 : AUC macro +0,007, micro +0,004, weighted +0,005 ; F1 macro fixe +0,012, calibré +0,020 ; F1 micro fixe -0,005, calibré -0,003. Par genre (AUC test) : gains nets Pagan 0,728 (réf. 0,617), Viking 0,848 (0,821), Deathcore 0,828 (0,805), Speed 0,784 (0,778) ; reculs Avant-Garde 0,666 (0,700) et Post 0,810 (0,832) — effet global petit et hétérogène, pas uniforme.
- **Artefacts :** `archives/2026_12_09_results_augmentations/` (modèle hash SHA-256 `3ed666c76fe2…` — **identique à `results/best_model.pth`**, vérifié le 09/12 ; seuils calibrés 23 genres, ROC, 4 matrices de confusion, barres, UMAP 2D/3D PNG+HTML, `train_augmentations_full_log.txt` + log filtré par époque, `evaluate_augmentations.txt`, `umap_augmentations.txt`).
- **Verdict :** **concluant au sens du critère figé avant run** — AUC macro test 0,755 >= 0,753 requis et F1 micro calibré 0,358 >= 0,351 requis — **mais marge faible** (+0,002 au-dessus du seuil AUC ; 1 run, pas de réplication multi-seeds : l'écart +0,007 reste compatible avec la variabilité inter-runs). Conformément au protocole annoncé, **arrêt avant tout commit et avant la suite du plan, en attente de validation de l'auteur** : si validée, EXP-CV-05 devient la nouvelle référence (augmentations conservées dans `src/dataset.py`, `num_workers=4` dans `src/train.py`) ; sinon, revert du code d'augmentation et restauration du modèle EXP-CV-04 depuis son archive, puis passage à §II.2.
- **Addendum du 09/12/2026 — Analyse TP/FP/FN et précision/rappel (critère de l'auteur) :** recalcul effectué sur le test (1 059 images, 1 672 positifs) avec les modèles et seuils archivés de chaque run, seuil fixe 0,50 et seuils calibrés propres à chaque run ; sortie complète par genre : `archives/2026_12_09_results_augmentations/analyse_tp_fp_fn_exp04_vs_exp05.txt`. Totaux :

  | Mode | Run | TP | FP | FN | TN | P micro | R micro | F1 micro | P macro | R macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-04 | 1 254 | 4 246 | 418 | 18 439 | 0,228 | 0,750 | 0,350 | 0,145 | 0,414 | 0,193 |
  | Fixe 0,50 | EXP-CV-05 | 1 300 | 4 574 | 372 | 18 111 | 0,221 | 0,778 | 0,345 | 0,143 | 0,445 | 0,205 |
  | Calibré | EXP-CV-04 | 876 | 2 318 | 796 | 20 367 | 0,274 | 0,524 | 0,360 | 0,179 | 0,346 | 0,209 |
  | Calibré | EXP-CV-05 | 932 | 2 624 | 740 | 20 061 | 0,262 | 0,557 | 0,357 | 0,193 | 0,393 | 0,230 |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **TP +46 (fixe) / +56 (calibré) et FN −46 / −56** (les deux sont le même mouvement, le support test étant fixe), **mais FP +328 (fixe) / +306 (calibré)** — la hausse des FP est ~6× celle des TP. La **précision micro baisse dans les deux modes** (fixe 0,228 → 0,221 ; calibré 0,274 → 0,262) et la précision macro fixe est quasi inchangée (0,145 → 0,143) ; seule la précision macro calibrée monte (0,179 → 0,193). Le gain d'EXP-CV-05 est donc un **gain de rappel** (micro +0,028 fixe / +0,033 calibré ; macro +0,031 / +0,047) **acheté par des faux positifs supplémentaires**, pas une amélioration de précision au niveau micro — c'est cohérent avec F1 micro fixe/calibré en léger recul (−0,005 / −0,003). À seuil fixe, les plus fortes hausses de FP : Power +90, Gothic +76, Heavy +72, Black +49, Doom +46 ; baisses : Thrash −29, Grindcore/Groove/Metalcore −18. En calibré (à interpréter avec prudence : le delta mélange modèle et choix de seuils sur validation), Avant-Garde +188 FP (seuil 0,40 très bas), Metalcore +96, Speed +78, compensés par Nu −119 et Stoner −131. **Conclusion de l'addendum : au critère TP/FP/précision micro de l'auteur, EXP-CV-05 n'est pas concluante, quand bien même elle satisfait le critère AUC macro figé avant run. Décision finale (valider / rejeter / répliquer) laissée à l'auteur ; aucun commit effectué.**
- **Décision du 09/12/2026 (revue de littérature) : augmentation conservée — EXP-CV-05 devient la référence.** Revue : les CNN exigent de gros volumes pour éviter le surapprentissage et l'augmentation (géométrique + chromatique préservant les labels) est la réponse standard côté données aux jeux limités [8] ; crop aléatoire et jitter améliorent la généralisation en retirant partiellement des traits sémantiques et en durcissant la tâche, ce qui force des traits plus robustes [9] ; l'augmentation automatique de type RandAugment confirme l'effet bénéfique en classification d'images [5]. Réserve de [8] prise en compte : les transformations chromatiques peuvent détruire un signal couleur — nos réglages sont doux (teinte 0,02, saturation ±0,2) et géométriquement prudents (pas de flip, logos préservés). Convergences avec les mesures : AUC validation +0,0116, AUC test en hausse sur micro/macro/weighted, F1 macro en hausse aux deux seuils, rappel en hausse ; la hausse des FP à seuil fixe se lit comme un déplacement du point de fonctionnement (probabilités plus positives, TP↑/FN↓) plutôt qu'une dégradation du classement (AUC, métrique indépendante du seuil, en hausse), et la précision macro calibrée progresse. Vigilance issue de [8][9] : une tâche durcie par l'augmentation converge plus lentement — la courbe validation montait encore à l'ep. 15, d'où l'inscription d'une passe longue séparée (20-25 époques) au plan (§II.1, séquence). En conséquence : les changements d'EXP-CV-05 sont conservés (branche `feat/cv-augmentations-exp05`, tag `v1.1-cv-augmentations-exp05`) et les expériences suivantes comparent à EXP-CV-05.

### EXP-CV-06 — DINOv2 ViT-B/14 gelé, phase A, ASL + augmentations (09/12/2026)

- **Question / hypothèse :** des features auto-supervisées génériques (DINOv2, ViT-B/14, 768D) suffisent-elles, en linear probe, à approcher ConvNeXt-Base fine-tunée sur les pochettes metal ? Si le gelé approche EXP-CV-05, la difficulté vient de la tâche/données ; s'il est très en dessous, le fine-tuning domaine-spécifique est le facteur clé [3,4].
- **Variable modifiée (une seule, paquet « backbone phase A ») :** backbone `facebook/dinov2-base` **gelé sur tout le run** (nouveau script `src/train_dinov2.py`, support `dinov2-base` ajouté dans `src/models.py`) vs ConvNeXt-Base d'EXP-CV-05 (supervisée ImageNet, dégel complet époques 4-15). La tête est inchangée (Dropout/Linear 512/GELU/Dropout/Linear 23, entrée adaptée 768D au lieu de 1024D). Le gel intégral fait partie du design phase A du plan ; l'effet du dégel DINOv2 relèvera d'une phase B séparée si la phase A est compétitive.
- **Protocole figé avant run :** même split (`random_state=42`), mêmes pipelines EXP-CV-05 (augmentations train uniquement, val/test évaluation), ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, `num_workers` train 4 / val 2. Tête seule entraînée, LR 1e-4 constant (celui de la phase linear probing d'EXP-CV-05), 15 époques max, early stopping patience 3 sur AUC macro validation, meilleur modèle sauvegardé par AUC macro val dans `results/best_model_dinov2.pth`. Durée estimée : ~10-20 min (forward ViT gelé, pas de backward backbone).
- **Critères figés avant run :** **compétitif** (phase B et candidature ensemble autorisées) si AUC macro test >= 0,70 ; **concluant au sens remplacement de la référence** si AUC macro test >= 0,760 (0,755 + 0,005) **et** F1 micro calibré >= 0,348 (chute max 0,01 vs EXP-CV-05) — dans ce cas arrêt pour validation de l'auteur avant commit. **Intermédiaire** (0,70 <= macro < 0,760) : arrêt pour décision de l'auteur (phase B/ensemble vs revert). **Non concluant** (macro < 0,70) : revert du code DINOv2 (retour à la configuration EXP-CV-05, la plus fonctionnelle), restauration des artefacts EXP-CV-05 dans `results/` depuis `archives/2026_12_09_results_augmentations/`, et passage automatique à la passe longue II.1bis.
- **Résultats :** entraînement arrêté par early stopping à l'époque 14 (patience 3) ; trajectoire AUC macro validation : ep.1 0,6494 → ep.8 0,7302 → meilleur ep.10-11 **0,7307**, puis plateau (ep.12 0,7294 / ep.13 0,7267 / ep.14 0,7299). Durée d'entraînement ~20 min (14 époques, ~70 s/époque + validation). **Test :** AUC micro 0,847 / macro **0,717** / weighted 0,720 ; F1 fixe micro 0,314 / macro 0,196 / weighted 0,329 / samples 0,317 ; F1 calibré micro 0,319 / macro 0,214 / weighted 0,379 / samples 0,322. Par genre (test, cf. `evaluate_dinov2.txt`) : AUC élevées malgré petit support — Viking 0,851 (n=13), Speed 0,816 (n=24), Pagan 0,807 (n=5) — mais F1 faibles (seuils instables sur petits supports : Nu, AUC 0,598, seuil calibré 0,32 → précision 0,007 pour un rappel 0,667, n=6). **Artefacts :** `archives/2026_12_09_results_dinov2/` — modèle (hash SHA-256 `3c72da7ab387…`), seuils calibrés, ROC, 4 matrices de confusion, barres, UMAP 2D/3D (PNG+HTML), logs train complet et filtré, `evaluate_dinov2.txt`, `umap_dinov2.txt`, `analyse_tp_fp_fn_exp05_vs_exp06.txt`.
- **Analyse TP/FP/FN (recalculée le 09/12/2026, même session, modèles et seuils archivés ; les comptes EXP-CV-05 recalculés diffèrent très légèrement de ceux consignés dans EXP-CV-05 — TP 1 291 vs 1 300 en fixe — variabilité d'inférence bf16 ; les deltas ci-dessous sont calculés dans la même session)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-05 (recalcul) | 1 291 | 4 516 | 381 | 18 169 | 0,222 | 0,772 | 0,345 | 0,143 | 0,436 | 0,202 |
  | Fixe 0,50 | EXP-CV-06 | 1 281 | 5 150 | 391 | 17 535 | 0,199 | 0,766 | 0,316 | 0,133 | 0,476 | 0,197 |
  | Calibré | EXP-CV-05 (recalcul) | 929 | 2 615 | 743 | 20 070 | 0,262 | 0,556 | 0,356 | 0,191 | 0,388 | 0,229 |
  | Calibré | EXP-CV-06 | 982 | 3 512 | 690 | 19 173 | 0,219 | 0,587 | 0,319 | 0,169 | 0,422 | 0,214 |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **non satisfait**. En fixe, TP −10 et FN +10 (léger recul de rappel), FP +634, précision micro 0,222 → 0,199. En calibré, TP +53 / FN −53 mais FP +897 (≈17× le gain TP), précision micro 0,262 → 0,219 et précision macro 0,191 → 0,169. Le seul gain est un gain de rappel macro (+0,041 fixe / +0,034 calibré) acheté en faux positifs — même profil qu'EXP-CV-05 vs EXP-CV-04, en plus marqué.
- **Verdict :** **intermédiaire au sens des critères figés avant run** — AUC macro test 0,717 ≥ 0,70 (compétitif : phase B/ensemble autorisées) mais < 0,760 requis pour remplacer la référence, et F1 micro calibré 0,319 < 0,348 (garde-fou non tenu). Les features génériques DINOv2 gelées sont donc substantielles (macro 0,717, devant les runs historiques BCE EXP-CV-02/03) mais le fine-tuning domaine-spécifique de ConvNeXt apporte **+0,038 AUC macro**. **Arrêt pour décision de l'auteur** (conformément au protocole annoncé) : (i) phase B (dégel des derniers blocs DINOv2, niveau 2 déjà codé dans `src/models.py`), (ii) candidature ensemble EXP-CV-05 + DINOv2 gelé, ou (iii) abandon de la piste DINOv2 (revert du code, retour à la configuration EXP-CV-05) et passage à la passe longue II.1bis. Aucun commit effectué dans l'attente de cette décision ; `results/best_model.pth` (EXP-CV-05) n'a pas été écrasé.
- **Décision du 09/12/2026 : phase B retenue** (dégel DINOv2) — voir EXP-CV-07. Vérification demandée par l'auteur et confirmée dans le code : la tête de classification est bien notre tête personnalisée (`src/models.py:58-64`, entrée 768D pour DINOv2) branchée sur l'embedding DINOv2, aucune tête DINO/ImageNet conservée ; en phase A, seul le niveau 1 était dégelé (tête seule, backbone intégralement gelé).

### EXP-CV-07 — DINOv2 phase B : dégel du dernier bloc ViT, ASL + augmentations (09/12/2026)

- **Question / hypothèse :** le fine-tuning du dernier bloc du ViT DINOv2 (bloc 12/12) suffit-il à combler l'écart de la phase A gelée (AUC macro test 0,717) vers la référence ConvNeXt fine-tunée EXP-CV-05 (0,755) ? Hypothèse : l'adaptation domaine du dernier bloc (features de haut niveau) apporte l'essentiel du gain du full fine-tuning, à coût VRAM/temps contenu — les 11 premiers blocs gelés conservent les features génériques basses/moyennes.
- **Variable modifiée (une seule vs EXP-CV-06) :** dégel du dernier bloc de l'encodeur DINOv2 (`encoder.layer[-1]`, niveau 2 de `unfreeze_layers`, `src/models.py:119-123`) **dès le début du run**, en plus de la tête personnalisée — au lieu du backbone intégralement gelé de la phase A. Nouveau script `src/train_dinov2_phaseb.py` (dérivé de `src/train_dinov2.py`) ; tout le reste est identique à EXP-CV-06 : tête (`Dropout/Linear 768→512/GELU/Dropout/Linear 512→23`), ASL, LR 1e-4 constant appliqué aux paramètres dégelés (tête + bloc 12, pas de LR différencié — ce serait une seconde variable), batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16. Les blocs 1-11 et l'embedding de patchs restent gelés.
- **Protocole figé avant run :** même split (`random_state=42`), pipelines EXP-CV-05 (augmentations train uniquement), ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), 15 époques max, early stopping patience 3 sur AUC macro validation, meilleur modèle sauvegardé dans `results/best_model_dinov2_phaseb.pth` (ni EXP-CV-05 ni la phase A écrasés). Durée estimée : ~20-30 min (backward limité au bloc 12 + tête).
- **Critères figés avant run :** **concluant — remplacement de la référence** si AUC macro test >= 0,760 **et** F1 micro calibré >= 0,348 (mêmes seuils qu'EXP-CV-06) : arrêt pour validation de l'auteur avant commit. **Progrès exploitable** si 0,722 <= AUC macro test < 0,760 (gain >= +0,005 vs phase A gelée, sans égaler la référence) : arrêt pour décision de l'auteur (candidature ensemble EXP-CV-05 + phase B vs abandon). **Non concluant** si AUC macro test < 0,722 : le dégel du bloc 12 n'apporte rien vs le gelé — revert du code DINOv2 (retour à la configuration EXP-CV-05, la plus fonctionnelle), restauration des artefacts EXP-CV-05 dans `results/` depuis `archives/2026_12_09_results_augmentations/`, passage automatique à la passe longue II.1bis. Dans tous les cas, verdict également lu au critère TP/FP/précision micro (cf. EXP-CV-05/06).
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
- **Verdict :** **concluant au sens des critères figés avant run** — AUC macro test 0,784 ≥ 0,760 requis **et** F1 micro calibré 0,373 ≥ 0,348 requis ; c'est la première configuration qui dépasse la référence EXP-CV-05 sur AUC macro (+0,029), AUC micro (+0,010), F1 macro calibré (+0,026 vs sortie evaluate EXP-CV-05) **et** au critère TP/FP/précision en mode fixe. L'adaptation du seul dernier bloc ViT apporte l'essentiel du gain (+0,067 AUC macro vs gelé) — le fine-tuning de features de haut niveau est le facteur différenciant, pas le backbone en soi. **Arrêt pour validation de l'auteur avant tout commit** (protocole annoncé) : si validée, EXP-CV-07 devient la référence (`results/best_model.pth` remplacé par le modèle phase B, commits EXP-CV-06 puis EXP-CV-07 sur la branche `feat/cv-dinov2-phaseb-exp07`, tag puis PR) ; sinon, les artefacts EXP-CV-05 restent la référence en place et la piste DINOv2 peut être écartée ou réservée à un ensemble. Vigilance : 1 run sans seed train fixé, mais écart large (+0,029 macro) loin du bruit inter-runs ; convergence très rapide (meilleur ep.3, perte val en hausse ensuite) — une passe longue n'a pas de sens sur cette configuration, un éventuel réglage viserait plutôt LR du bloc dégelé (expérience séparée).
- **Décision du 09/12/2026 : validée par l'auteur — EXP-CV-07 devient la référence.** Commit sur `feat/cv-dinov2-phaseb-exp07` (commits EXP-CV-06 puis EXP-CV-07), tag `v1.2-cv-dinov2-phaseb-exp07` ; `results/best_model.pth` local remplacé par le modèle phase B (hash `013554104d58…`), seuils et figures de référence alignés depuis l'archive `archives/2026_12_09_results_dinov2_phaseb/`. Point d'attention consigné : `src/evaluate.py` et `src/umap_embeddings.py` gardent `architecture='convnext-base'` par défaut — évaluer la référence exige `architecture='dinov2-base'`. Suite immédiate décidée par l'auteur : EXP-CV-08, dégel plus profond/complet de DINOv2 (voir entrée suivante).

### EXP-CV-08 — DINOv2 dégel complet (full fine-tuning), ASL + augmentations (09/12/2026)

- **Question / hypothèse :** après le gain du dégel du bloc 12 (EXP-CV-07, AUC macro test 0,784), le dégel de **tout** le ViT apporte-t-il un gain supplémentaire sur les pochettes metal, ou la convergence rapide/surapprentissage observés en phase B (meilleur ep.3) se soldent-ils par une dégradation ? Faisabilité matérielle vérifiée avant run : backward complet batch 32 (87,0 M paramètres entraînables) = **4,78 Go VRAM alloués / 5,17 Go réservés** sur les 8 Go de la RTX 5070 — le dégel complet tient, pas de repli nécessaire sur les 4 derniers blocs.
- **Variable modifiée (une seule vs EXP-CV-07) :** profondeur de dégel — **niveau 3 (tout le réseau)** dès le début du run, au lieu du seul bloc 12 (niveau 2). Nouveau script `src/train_dinov2_full.py` (dérivé de `src/train_dinov2_phaseb.py`) ; tout le reste est identique à EXP-CV-07 : tête personnalisée inchangée, ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), LR 1e-4 constant pour tous les paramètres (pas de LR différencié ni de warmup — ce seraient des variables supplémentaires ; l'early stopping sur AUC macro validation protège le checkpoint), batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, mêmes pipelines EXP-CV-05.
- **Protocole figé avant run :** même split (`random_state=42`), 15 époques max, early stopping patience 3 sur AUC macro validation, meilleur modèle sauvegardé dans `results/best_model_dinov2_full.pth` (la référence EXP-CV-07 `results/best_model.pth` n'est pas écrasée). Durée estimée : ~15-30 min selon l'époque d'arrêt (backward complet plus coûteux que la phase B).
- **Critères figés avant run :** **concluant — remplacement de la référence EXP-CV-07** si AUC macro test ≥ 0,789 (+0,005 vs 0,784) **et** F1 micro calibré ≥ 0,363 (chute max 0,01 vs 0,373) : arrêt pour validation de l'auteur avant commit. **Équivalence** si 0,774 ≤ AUC macro test < 0,789 : arrêt pour décision de l'auteur (conserver EXP-CV-07, plus simple à entraîner, vs ensemble). **Non concluant** si AUC macro test < 0,774 (chute > 0,010) : revert du script EXP-CV-08, retour à la configuration EXP-CV-07 (référence fonctionnelle), artefacts `results/` restaurés depuis `archives/2026_12_09_results_dinov2_phaseb/` ; l'échelon intermédiaire (4 derniers blocs dégelés) ne serait lancé que sur décision explicite de l'auteur, comme expérience séparée. Dans tous les cas, lecture TP/FP/précision micro jointe au verdict.
- **Résultats :** 15/15 époques sans early stopping (micro-améliorations val continues, patience jamais atteinte). Trajectoire AUC macro validation : ep.1 **0,5322** (effondrement immédiat des features pré-entraînées) → ep.5 0,5753 → ep.10 0,6040 → **meilleur ep.13 0,6213** ; perte train quasi plate (~0,038) dès ep.3 — le réseau réapprend lentement sans jamais retrouver le niveau gelé/phase B. Durée ~27 min (15 époques, ~105 s/époque). **Test :** AUC micro 0,827 / macro **0,619** / weighted 0,645 ; F1 fixe micro 0,285 / macro 0,106 ; F1 calibré micro 0,212 / macro 0,145 (cf. `evaluate_dinov2_full.txt` ; seuls Power 0,753 et Symphonic 0,716 gardent une AUC correcte, Nu 0,308 et Pagan 0,417 sous le hasard). **Artefacts :** `archives/2026_12_09_results_dinov2_full/` — modèle (hash SHA-256 `da7a61b67c97…`), seuils calibrés, ROC, 4 matrices, barres, logs train complet et filtré, `evaluate_dinov2_full.txt`, `analyse_tp_fp_fn_exp07_vs_exp08.txt` (pas d'UMAP : configuration écartée, cf. §II.7 « UMAP finalistes seulement »).
- **Analyse TP/FP/FN (même session que la référence, modèles/seuils archivés)** : fixe — TP 1 293, FP 6 072, FN 379, précision micro 0,176 (vs EXP-CV-07 : TP −34, FP **+1 638**, précision micro −0,055) ; calibré — TP 1 017, FP 6 972, FN 655, précision micro 0,127 (FP **+4 694**, précision micro −0,156). Critère TP/FP/précision : largement non satisfait dans les deux modes.
- **Verdict :** **non concluant au sens des critères figés avant run** — AUC macro test 0,619 < 0,774 requis (et < 0,717 de la phase A gelée : le dégel complet à LR 1e-4 constant **détruit** les features DINOv2 dès la première époque, 0,5322 val, puis ne s'en remet pas en 15 époques). **Revert appliqué** : script `src/train_dinov2_full.py` supprimé du dépôt, référence EXP-CV-07 inchangée (`results/best_model.pth` hash `013554104d58…`, figures restaurées depuis `archives/2026_12_09_results_dinov2_phaseb/`). Interprétation : à LR uniforme 1e-4, tout le ViT est trop instable pour ce dataset (~8 500 images train) — soit la profondeur dégelée est en cause, soit le LR commun (1e-4 adapté à la tête seule/bloc unique, trop élevé pour un FT complet de ViT, où 1e-5–3e-5 serait l'ordre de grandeur usuel). Les deux facteurs restent confondus dans cet échec ; EXP-CV-09 (4 derniers blocs, LR inchangé) isole la profondeur à LR constant, un éventuel réglage LR du backbone relèverait d'une expérience séparée.

### EXP-CV-09 — DINOv2 dégel des 4 derniers blocs, ASL + augmentations (09/12/2026)

- **Question / hypothèse :** le dégel complet ayant effondré les features (EXP-CV-08, val ep.1 0,5322), un dégel intermédiaire des **4 derniers blocs** (9–12) apporte-t-il un gain sur le bloc unique (EXP-CV-07, macro test 0,784) sans détruire les blocs bas/moyens gelés ? C'est le repli « plus profond » prévu par l'auteur après l'échec du complet. Vigilance : si l'effondrement d'EXP-CV-08 vient du LR 1e-4 plutôt que de la profondeur, EXP-CV-09 peut aussi régresser — le run le dira (l'ep.1 val sera le signal immédiat).
- **Variable modifiée (une seule vs EXP-CV-07) :** profondeur de dégel — **blocs 9, 10, 11, 12** dégelés dès le début, au lieu du seul bloc 12. Helper `unfreeze_last_n_blocks(..., n_blocks=4)` ajouté dans `src/models.py` ; nouveau script `src/train_dinov2_4blocks.py`. Tout le reste identique à EXP-CV-07 : tête personnalisée, ASL (`gamma_pos=1,0`, `gamma_neg=4,0`, `clip=0,05`), LR 1e-4 constant commun (pas de LR différencié — ce serait une seconde variable, expérience séparée si celle-ci échoue), batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, pipelines EXP-CV-05.
- **Protocole figé avant run :** même split (`random_state=42`), 15 époques max, early stopping patience 3 sur AUC macro validation, meilleur modèle dans `results/best_model_dinov2_4blocks.pth` (référence EXP-CV-07 non écrasée). Durée estimée ~15-25 min.
- **Critères figés avant run (mêmes seuils qu'EXP-CV-08, vs référence EXP-CV-07) :** **concluant** si AUC macro test ≥ 0,789 **et** F1 micro calibré ≥ 0,363 : arrêt pour validation de l'auteur avant commit. **Équivalence** si 0,774 ≤ macro < 0,789 : arrêt pour décision de l'auteur. **Non concluant** si macro < 0,774 : revert du script EXP-CV-09 (retour config EXP-CV-07), artefacts `results/` restaurés depuis `archives/2026_12_09_results_dinov2_phaseb/` ; la piste suivante serait alors un réglage LR du backbone (expérience séparée, à décider avec l'auteur), pas un dégel plus profond. Lecture TP/FP/précision jointe dans tous les cas.
- **Résultats :** entraînement arrêté par early stopping à l'époque 10 ; trajectoire AUC macro validation : ep.1 0,7097 (pas d'effondrement — les blocs bas gelés stabilisent, contrairement au dégel complet d'EXP-CV-08 à 0,5322) → ep.3 0,7886 → **meilleur ep.7 0,7912**, puis plateau ep.4-8 (~0,787-0,791) et déclin ep.9-10 (0,7843 / 0,7734). Durée ~15 min de temps actif (10 époques, pause utilisateur au milieu sans effet sur le run). **Test :** AUC micro 0,874 / macro **0,797** / weighted 0,789 ; F1 fixe micro 0,353 / macro 0,232 / weighted 0,389 / samples 0,370 ; F1 calibré micro **0,383** / macro **0,278** / weighted 0,436 / samples 0,402 (cf. `evaluate_dinov2_4blocks.txt`). Par genre : AUC élevées et homogènes (Deathcore 0,885, Viking 0,873, Power 0,864, Pagan 0,850, Speed 0,849, Post 0,835) ; Avant-Garde reste le point faible en F1 (AUC 0,736 mais F1 0,025 en calibré, seuil 0,52, précision 0,015) et Industrial F1 fixe 0,000. **Artefacts :** `archives/2026_12_09_results_dinov2_4blocks/` — modèle (hash SHA-256 `d3bb73e7ee9d…`), seuils calibrés, ROC, 4 matrices, barres, UMAP 2D/3D (PNG+HTML), logs train complet et filtré, `evaluate_dinov2_4blocks.txt`, `umap_dinov2_4blocks.txt`, `analyse_tp_fp_fn_exp07_vs_exp09.txt`.
- **Analyse TP/FP/FN (même session, modèles/seuils archivés ; comptes EXP-CV-07 identiques au recalcul d'EXP-CV-08)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-07 (référence) | 1 327 | 4 434 | 345 | 18 251 | 0,230 | 0,794 | 0,357 | 0,142 | 0,498 | 0,218 |
  | Fixe 0,50 | EXP-CV-09 (4 blocs) | 1 285 | **4 291** | 387 | **18 394** | 0,230 | 0,769 | 0,355 | **0,154** | **0,525** | **0,233** |
  | Calibré | EXP-CV-07 (référence) | 900 | 2 278 | 772 | 20 407 | 0,283 | 0,538 | 0,371 | 0,234 | 0,378 | 0,256 |
  | Calibré | EXP-CV-09 (4 blocs) | **951** | 2 375 | **721** | 20 310 | **0,286** | **0,569** | **0,381** | 0,230 | **0,415** | **0,276** |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **partiellement satisfaite, honnêtement mitigée**. En fixe : FP −143 et précision macro +0,012, mais TP −42 / FN +42 et précision micro plate (0,230 → 0,230) — le modèle est plus conservateur sur les fréquents, meilleur sur les rares (rappel macro +0,027). En calibré : TP +51 / FN −51, précision micro +0,003, F1 micro +0,009 et macro +0,020, au prix de FP +97 (seuils propres à chaque run, à lire avec prudence). Le gain net est un gain de classement (AUC macro +0,013) et de F1 macro, pas un gain uniforme TP/FP en fixe.
- **Verdict :** **concluant au sens des critères figés avant run** — AUC macro test 0,797 ≥ 0,789 requis **et** F1 micro calibré 0,383 ≥ 0,363 requis (marge +0,020) ; F1 macro calibré 0,278 vs 0,256 en EXP-CV-07, AUC weighted 0,789 vs 0,780. Le dégel intermédiaire (4 blocs) fonctionne là où le complet s'effondrait : la profondeur dégelée modérée à LR 1e-4 est viable, le palier se situe entre 1 et 4 blocs (gain macro +0,013 vs bloc unique, val quasi égale 0,7912 vs 0,7928 — l'essentiel du gain test vient des genres rares). **Arrêt pour validation de l'auteur avant tout commit** (protocole annoncé) : si validée, EXP-CV-09 devient la référence (`results/best_model.pth` remplacé, commits sur `feat/cv-dinov2-4blocks-exp09`, tag puis PR) ; sinon la configuration EXP-CV-07 reste la référence en place. Vigilances : 1 run sans seed train (écart macro +0,013, au-dessus du bruit usuel mais pas massif) ; AUC micro fixe quasi inchangée (0,874 vs 0,877). Piste LR backbone (EXP-CV-08 à 1e-5–3e-5) non entamée : elle reste une expérience séparée possible ensuite, de même que l'ensemble EXP-CV-07 + EXP-CV-09.
- **Décision du 09/12/2026 : validée par l'auteur — EXP-CV-09 devient la référence.** Commit sur `feat/cv-dinov2-4blocks-exp09`, tag `v1.3-cv-dinov2-4blocks-exp09` ; `results/best_model.pth` local remplacé par le modèle 4 blocs (hash `d3bb73e7ee9d…`), seuils et figures de référence alignés depuis l'archive `archives/2026_12_09_results_dinov2_4blocks/`. Réserve consignée au verdict (gain TP/FP fixe mitigé, écart macro +0,013 sur 1 run) acceptée par l'auteur. Point d'attention inchangé : `src/evaluate.py` et `src/umap_embeddings.py` gardent `architecture='convnext-base'` par défaut — évaluer la référence exige `architecture='dinov2-base'`.

### EXP-CV-10 — Réglage ASL fin : `gamma_pos` 1,0 → 0 sur la référence EXP-CV-09 (09/12/2026)

- **Question / hypothèse :** notre `gamma_pos=1,0` s'écarte du papier Ridnik et al. [2] (`γ+=0`, `γ−=4`, `m=0,05` sur leurs benchmarks principaux — cf. note EXP-CV-04). Aligner `gamma_pos` sur 0 (positifs non focalisés, perte = −log p standard côté positifs) améliore-t-il les genres rares sans dégrader les fréquents, sur la configuration de référence actuelle (DINOv2 4 blocs) ? Première des 2-3 variantes maximales du §II.4, un dernier réglage ASL à la fois.
- **Variable modifiée (une seule vs EXP-CV-09) :** `gamma_pos` de l'AsymmetricLoss **1,0 → 0,0** (`gamma_neg=4,0` et `clip=0,05` inchangés). Nouveau script `src/train_dinov2_gammapos0.py` (dérivé de `src/train_dinov2_4blocks.py`) ; tout le reste identique à EXP-CV-09 : DINOv2 ViT-B/14, blocs 9-12 + tête dégelés dès le début, LR 1e-4 constant, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, pipelines EXP-CV-05, 15 époques max, patience 3.
- **Protocole figé avant run :** même split (`random_state=42`), meilleur modèle sauvegardé dans `results/best_model_dinov2_gammapos0.pth` (référence EXP-CV-09 `results/best_model.pth` non écrasée). Durée estimée ~15 min (référence EXP-CV-09 : ~15 min actif, 10 époques).
- **Critères figés avant run :** **concluant — remplacement de la référence EXP-CV-09** si AUC macro test ≥ 0,802 (0,797 + 0,005) **et** F1 micro calibré ≥ 0,373 (chute max 0,01 vs 0,383) : arrêt pour validation de l'auteur avant commit. **Équivalence** si 0,787 ≤ AUC macro test < 0,802 (à ±0,01 de la référence) : arrêt pour décision de l'auteur (conserver EXP-CV-09 vs ce réglage). **Non concluant** si AUC macro test < 0,787 : revert du script EXP-CV-10, retour à la configuration EXP-CV-09 (référence fonctionnelle), artefacts `results/` restaurés depuis `archives/2026_12_09_results_dinov2_4blocks/` ; la seconde variante II.4 (`gamma_neg` 4 → 2 ou 6) ne serait lancée que sur décision de l'auteur, comme expérience séparée. Lecture TP/FP/précision jointe dans tous les cas.
- **Résultats :** entraînement arrêté par early stopping à l'époque 9 ; trajectoire AUC macro validation : ep.1 0,7226 → ep.3 0,7767 → **meilleur ep.6 0,7870** (contre 0,7912 en EXP-CV-09), puis reflux ep.7-9 (0,7740 / 0,7716 / 0,7774). **Test :** AUC micro 0,880 / macro **0,789** / weighted 0,786 ; F1 fixe micro 0,303 / macro 0,199 / weighted 0,337 / samples 0,323 ; F1 calibré micro 0,384 / macro 0,256 / weighted 0,433 / samples 0,401 (cf. `evaluate_dinov2_gammapos0.txt`). **Artefacts :** `archives/2026_12_09_results_dinov2_gammapos0/` — modèle (hash SHA-256 `972dfd3b32de…`), seuils calibrés, ROC, 4 matrices, barres, logs train complet et filtré, `evaluate_dinov2_gammapos0.txt`, `analyse_tp_fp_fn_exp09_vs_exp10.txt` (pas d'UMAP : résultat non concluant en remplacement, cf. verdict).
- **Analyse TP/FP/FN (même session, modèles/seuils archivés)** :

  | Mode | Modèle | TP | FP | FN | TN | Préc. micro | Rappel micro | F1 micro | Préc. macro | Rappel macro | F1 macro |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixe 0,50 | EXP-CV-09 (référence) | 1 285 | 4 291 | 387 | 18 394 | 0,230 | 0,769 | 0,355 | 0,154 | 0,525 | 0,233 |
  | Fixe 0,50 | EXP-CV-10 (`gamma_pos=0`) | 1 441 | **6 361** | 231 | 16 324 | **0,185** | 0,862 | 0,304 | 0,126 | 0,569 | 0,201 |
  | Calibré | EXP-CV-09 (référence) | 951 | 2 375 | 721 | 20 310 | 0,286 | 0,569 | 0,381 | 0,230 | 0,415 | 0,276 |
  | Calibré | EXP-CV-10 (`gamma_pos=0`) | 960 | 2 380 | 712 | 20 305 | 0,287 | 0,574 | 0,383 | 0,229 | 0,402 | 0,255 |

  Lecture au critère « TP en hausse, FP/FN en baisse, précision en hausse » : **non satisfaisante**. En fixe, `gamma_pos=0` relève les probabilités positives (TP +156 mais FP +2 070, précision micro −0,046, F1 micro −0,050) : le point de fonctionnement fixe explose en faux positifs. En calibré, les comptes sont quasi identiques (TP +9, FP +5, précision micro +0,001) mais le F1 macro recule (−0,021) : le classement des genres rares ne s'améliore pas.
- **Verdict :** **équivalence au sens des critères figés avant run, non remplacement** — AUC macro test 0,789 ∈ [0,787 ; 0,802) requis pour l'équivalence, et < 0,802 requis pour le remplacement ; F1 micro calibré 0,384 ≥ 0,373 seul ne suffit pas (condition conjointe non remplie). Ni le critère strict TP/FP ni le F1 macro ne plaident pour `gamma_pos=0` sur ce dataset : la valeur 1,0 de la référence EXP-CV-09 est au moins aussi bonne, et nettement meilleure à seuil fixe. **Arrêt pour décision de l'auteur avant tout commit** (protocole annoncé) : conserver EXP-CV-09 comme référence et écarter ce réglage (revert du script, artefacts `results/` déjà restaurés depuis l'archive EXP-CV-09 — figures vérifiées identiques), ou valider EXP-CV-10 malgré l'équivalence (alignement papier [2]). La seconde variante II.4 (`gamma_neg` 4 → 2 ou 6) resterait une expérience séparée, sur décision de l'auteur.
- **Décision du 09/12/2026 : EXP-CV-09 conservée comme référence, `gamma_pos=0` écarté.** Script `src/train_dinov2_gammapos0.py` supprimé (revert), branche EXP-CV-10 supprimée après report de cette entrée sur la branche de référence ; artefacts EXP-CV-10 conservés uniquement dans `archives/2026_12_09_results_dinov2_gammapos0/`. Aucun commit de code, aucun nouveau tag : la référence fonctionnelle reste EXP-CV-09 (4 blocs, `gamma_pos=1,0`, tag `v1.3-cv-dinov2-4blocks-exp09`), `results/best_model.pth` inchangé.

### EXP-CV-11 — Réglage ASL fin (suite II.4) : `gamma_neg` 4,0 → 2,0 sur la référence EXP-CV-09 (09/12/2026)

- **Question / hypothèse :** après l'échec relatif d'EXP-CV-10 (`gamma_pos=0` : équivalence macro mais FP fixes +2 070), tester l'autre curseur du §II.4 : `gamma_neg` 4,0 → 2,0. Baisser `gamma_neg` réduit la focalisation qui écrase les négatifs faciles ; le gradient négatif relatif remonte, ce qui devrait rendre le modèle plus conservateur (précision micro en hausse, FP en baisse — le point faible actuel : précision micro fixe 0,230 en EXP-CV-09), au prix possible d'un rappel en baisse. Seconde et dernière variante ASL du budget II.4 (2-3 runs max).
- **Variable modifiée (une seule vs EXP-CV-09) :** `gamma_neg` de l'AsymmetricLoss **4,0 → 2,0** (`gamma_pos=1,0` et `clip=0,05` inchangés — retour au `gamma_pos` de référence après EXP-CV-10). Nouveau script `src/train_dinov2_gammaneg2.py` (dérivé de `src/train_dinov2_4blocks.py`) ; tout le reste identique à EXP-CV-09 : DINOv2 ViT-B/14, blocs 9-12 + tête dégelés dès le début, LR 1e-4 constant, batch 32, AdamW `weight_decay=1e-2`, AMP bfloat16, pipelines EXP-CV-05, 15 époques max, patience 3.
- **Protocole figé avant run :** même split (`random_state=42`), meilleur modèle sauvegardé dans `results/best_model_dinov2_gammaneg2.pth` (référence EXP-CV-09 `results/best_model.pth` non écrasée). Durée estimée ~15 min (référence EXP-CV-09 : ~15 min actif, 10 époques ; EXP-CV-10 : 9 époques).
- **Critères figés avant run :** **concluant — remplacement de la référence EXP-CV-09** si AUC macro test ≥ 0,802 (0,797 + 0,005) **et** F1 micro calibré ≥ 0,373 (chute max 0,01 vs 0,383) : arrêt pour validation de l'auteur avant commit. **Équivalence** si 0,787 ≤ AUC macro test < 0,802 : arrêt pour décision de l'auteur. **Non concluant** si AUC macro test < 0,787 : revert du script EXP-CV-11, retour à la configuration EXP-CV-09 (référence fonctionnelle), artefacts `results/` restaurés depuis `archives/2026_12_09_results_dinov2_4blocks/`. Lecture TP/FP/précision jointe dans tous les cas ; la variante `gamma_neg=6` ne serait lancée que sur décision explicite de l'auteur (elle va à l'encontre de l'hypothèse précision ci-dessus).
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
| EXP-CV-09 | **ASL + augmentations, DINOv2-B 4 derniers blocs dégelés 09/12 (référence actuelle, validée)** | 0,874 | **0,797** | 0,789 | 0,232 | 0,278 | 0,353 | 0,383 |
| EXP-CV-10 | ASL (`gamma_pos=0`) + augmentations, DINOv2-B 4 blocs 09/12 — **équivalence, écartée le 09/12/2026 (EXP-CV-09 conservée)** | 0,880 | 0,789 | 0,786 | 0,199 | 0,256 | 0,303 | 0,384 |
| EXP-CV-11 | ASL (`gamma_neg=2`) + augmentations, DINOv2-B 4 blocs 09/12 — **non concluante, revert appliqué** | 0,877 | 0,785 | 0,778 | 0,153 | 0,253 | 0,438 | 0,356 |

Lecture : les lignes EXP-01/02 ne sont comparables entre elles qu'avec prudence vis-à-vis d'EXP-03/04 (protocoles historiques non consignés). Le couple contrôlé EXP-03/04 isole l'effet de la loss : gain ASL net, tiré par la macro (genres rares). EXP-CV-05 isole l'effet des augmentations légères vs EXP-CV-04 : gain macro faible (+0,007 AUC, +0,020 F1 macro calibré), critère figé atteint de justesse ; conservée le 09/12/2026 sur revue de littérature [5,8,9] (voir décision dans l'entrée EXP-CV-05), malgré un F1/precision micro en léger recul tiré par la hausse des FP. EXP-CV-06 isole l'effet du backbone (DINOv2 gelé vs ConvNeXt fine-tunée, même pipeline augmenté) : −0,038 AUC macro, verdict intermédiaire (compétitif ≥ 0,70 sans atteindre le remplacement de référence). EXP-CV-07 isole l'effet du dégel du bloc 12 vs EXP-CV-06 gelée, à pipeline constant : **+0,067 AUC macro** (0,784), dépassant la référence EXP-CV-05 de +0,029 et satisfaisant les critères figés de remplacement — **validée par l'auteur le 09/12/2026 : nouvelle référence** (voir verdict EXP-CV-07).

### Échecs et impasses (à ne pas répéter)

- Le dégel complet DINOv2 à LR 1e-4 constant (EXP-CV-08) effondre les features dès l'ep.1 (val 0,53) et ne récupère pas : ne jamais lancer un FT complet de ViT au LR du linear probing sans expérience LR séparée.
- Le réglage fin ASL bilatéral est clos sans gain (EXP-CV-10/11) : `gamma_pos=0` explose les FP à seuil fixe (+2 070), `gamma_neg=2` effondre le rappel fixe (TP −585) ; ne pas retenter ces deux valeurs ni combiner les curseurs sans nouvelle hypothèse — le réglage de référence EXP-CV-09 domine les trois configurations testées en calibré.
- Le dégel partiel seul (EXP-CV-02) ne suffit pas : il est dominé par le full fine-tuning à loss égale.
- La BCE non pondérée à seuil fixe est structurellement aveugle aux genres rares sur ce dataset (EXP-CV-03) : toute comparaison future à seuil fixe doit être doublée de la calibration.

---

## Partie II — Plan d'actions pour la suite (mis à jour le 09/12/2026)

> II.1 est implémenté et conservé (EXP-CV-05, décision littérature du 09/12/2026) ; les autres actions restent à mener. Chaque action donnera lieu à une entrée EXP-CV-NN (§0) **pré-remplie avant run** avec hypothèse et critère de décision. Règles communes : split 42 inchangé ; référence courante = EXP-CV-09 (DINOv2, 4 derniers blocs dégelés, tag `v1.3-cv-dinov2-4blocks-exp09` ; EXP-CV-07 `v1.2-cv-dinov2-phaseb-exp07` remplacée le 09/12/2026) ; une variable à la fois ; archivage complet + `evaluate_<run>.txt` à chaque run ; métrique primaire = AUC macro test, garde-fous = F1 micro calibré et comptes TP/FP/FN (précision micro).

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
| — | Total restant au 09/12/2026 | **3–4 runs** | **~2 h 10–2 h 40 de calcul séquentiel**, hors UMAP | Chaque run : entrée EXP-CV-NN avant/après + analyse TP/FP/FN |

Chaque étape est indépendante : si une étape échoue (critère non atteint), on revient à la référence précédente et on le consigne comme échec documenté — c'est l'objet du cahier.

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

---

*Version du 09/12/2026. EXP-CV-05 (II.1) remplacée comme référence par EXP-CV-07 (II.2 phase B, macro test 0,784, tag `v1.2-cv-dinov2-phaseb-exp07`), elle-même remplacée par EXP-CV-09 (4 derniers blocs, macro test 0,797) validée par l'auteur le 09/12/2026 ; tag `v1.3-cv-dinov2-4blocks-exp09`. EXP-CV-08 (dégel complet LR 1e-4) : échec franc (macro test 0,619), revert appliqué, non retenue. EXP-CV-10 (II.4, `gamma_pos=0`) : équivalence (macro test 0,789), écartée, script reverté. EXP-CV-11 (II.4, `gamma_neg=2`) : non concluante (macro test 0,785), revert appliqué — le budget II.4 ASL est clos sans gain, la référence reste EXP-CV-09 (`gamma_pos=1,0`, `gamma_neg=4,0`).*
