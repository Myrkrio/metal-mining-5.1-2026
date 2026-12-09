# Cahier de recherche — Classification multi-label de pochettes (CV)

> **Projet :** PAO Metal Mining (INSA Rouen) — classification multi-label de pochettes d'albums metal par genre (`src/`, ConvNeXt).
> **Créé le :** 8 décembre 2026.
> **Modèle de référence actuel :** `results/best_model.pth` = run AsymmetricLoss du 08/12/2026 (voir EXP-CV-04).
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

### EXP-CV-04 — AsymmetricLoss du 08/12/2026 (référence actuelle)

- **Hypothèse :** sur un dataset multi-label déséquilibré 74×, traiter positifs et négatifs asymétriquement (focalisation sur les négatifs difficiles, décalage de probabilité des négatifs faciles) améliore les genres rares sans dégrader les fréquents [2].
- **Variable modifiée :** loss uniquement — `AsymmetricLoss(gamma_pos=1, gamma_neg=4, clip=0,05)` (`src/train.py:56-80`) vs BCE d'EXP-CV-03. Tout le reste est identique.
- **Trajectoire validation (AUC macro)** : 0,6695 (ep. 1) → 0,7244 (ep. 5) → 0,7390 (ep. 10) → **0,7428 (ep. 15, meilleur modèle)**. *Source : `archives/2026_12_08_results_asymmetricloss/train_asymmetric_full_log.txt`.*
- **Test :** AUC micro 0,863 / macro 0,748 / weighted 0,749 ; F1 fixe micro 0,350 / macro 0,193 / weighted 0,357 ; F1 calibré micro 0,361 / macro 0,210 / weighted 0,393 / samples 0,363.
- **Artefacts :** `archives/2026_12_08_results_asymmetricloss/` (modèle hash `daa8be4e87ba…` — **identique à `results/best_model.pth`**, vérifié le 08/12 ; seuils, ROC, 4 matrices, barres, UMAP 2D/3D, log complet).
- **Lecture par genre (test, sortie `evaluate.py` du 08/12) :** gains d'AUC concentrés sur les genres rares — Pagan 0,617 (BCE 0,308), Viking 0,821 (0,565), Deathcore 0,805 (0,688), Post 0,832 (0,740), Avant-Garde 0,700 (0,607), Speed 0,778 (0,682). À seuil fixe, 17 genres sur 23 reçoivent des prédictions positives (contre 4 en BCE).
- **Verdict :** ASL retenue comme perte de référence. Avantage mesuré vs BCE contrôlée : AUC macro **+0,057**, F1 macro fixe **+0,124**, F1 macro calibré +0,051 ; seul le F1 micro/samples calibré recule (−0,042 / −0,035), porté par les genres fréquents. Écart large et cohérent par genre, donc retenu malgré l'absence de seed train et de réplication multi-seeds.
- **Note papier :** Ridnik et al. [2] utilisent `γ−=4, γ+=0, m=0,05` sur leurs benchmarks principaux ; notre `gamma_pos=1,0` s'en écarte — c'est un réglage à explorer (§II.4), pas une erreur.

### Synthèse comparative (test)

| Expérience | Loss / périmètre | AUC micro | AUC macro | AUC weighted | F1 macro fixe | F1 macro cal. | F1 micro fixe | F1 micro cal. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EXP-CV-01 | BCE, full FT (historique) | 0,849 | 0,724 | 0,736 | 0,131 | 0,195 | 0,362 | 0,335 |
| EXP-CV-02 | BCE, dégel partiel (historique) | 0,848 | 0,712 | 0,718 | 0,097 | 0,186 | 0,317 | 0,309 |
| EXP-CV-03 | BCE contrôlée 08/12 (LP→full) | 0,855 | 0,691 | 0,736 | 0,069 | 0,159 | 0,269 | 0,403 |
| EXP-CV-04 | **ASL contrôlée 08/12 (référence)** | **0,863** | **0,748** | **0,749** | **0,193** | **0,210** | 0,350 | 0,361 |

Lecture : les lignes EXP-01/02 ne sont comparables entre elles qu'avec prudence vis-à-vis d'EXP-03/04 (protocoles historiques non consignés). Le couple contrôlé EXP-03/04 isole l'effet de la loss : gain ASL net, tiré par la macro (genres rares).

### Échecs et impasses (à ne pas répéter)

- Le dégel partiel seul (EXP-CV-02) ne suffit pas : il est dominé par le full fine-tuning à loss égale.
- La BCE non pondérée à seuil fixe est structurellement aveugle aux genres rares sur ce dataset (EXP-CV-03) : toute comparaison future à seuil fixe doit être doublée de la calibration.

---

## Partie II — Plan d'actions pour la suite (à valider, non implémenté)

> Aucune des actions ci-dessous n'est implémentée à la date de création de ce document. Chaque action donnera lieu à une entrée EXP-CV-NN (§0) **pré-remplie avant run** avec hypothèse et critère de décision. Règles communes : split 42 inchangé ; ASL = perte de référence (EXP-CV-04) ; une variable à la fois ; archivage complet + `evaluate_<run>.txt` à chaque run ; métrique primaire = AUC macro test, garde-fou = F1 micro calibré.

### II.1 — Augmentations légères sur le train uniquement (**priorité 1**)

- **Justification :** aujourd'hui train/val/test partagent la même pipeline sans augmentation (`src/dataset.py:160-169`). Avec 10 645 images pour 23 classes très déséquilibrées, c'est le levier classique de régularisation [5] : il devrait surtout aider les genres rares, qui sur-apprennent vite.
- **Candidat (intensité volontairement faible, adaptée aux pochettes) :** `RandomResizedCrop` doux (échelle 0,85–1,0), `ColorJitter` faible (luminosité/contraste/saturation ±0,2, teinte ±0,02 — la palette est un signal de genre, on ne la détruit pas), petite affine (translation ±3 %, rotation ±5°, échelle 0,95–1,05) ; éventuellement `TrivialAugmentWide` ou RandAugment (2 ops, magnitude 9) [5] en variante. **Éviter le flip horizontal en première passe** : il dénature logos et typographies, très présents sur les covers — à tester seulement en variante séparée.
- **Mise en œuvre prévue :** séparer `train_transform` / `eval_transform` dans `get_dataloaders()` (`src/dataset.py`) ; val/test inchangés. Point d'infrastructure (08/12/2026, specs machine) : les augmentations PIL risquent de saturer le data-loading à `num_workers=2` actuel (`src/train.py:66`) — passer à 4–6 workers (Ultra 7 / 32 Go largement suffisants) et consigner la valeur retenue dans l'entrée d'expérience ; ce n'est pas une variable du modèle, mais doit rester tracé. Durée estimée du run augmenté : ~35–45 min (voir §II.7).
- **Protocole :** tout le reste identique à EXP-CV-04 (ASL, dégel, 15 époques). Si la courbe val est encore nettement croissante à l'ep. 15, une seconde passe à 20–25 époques sera une expérience séparée.
- **Critère de décision (à figer avant run) :** garder si AUC macro test ≥ 0,748 + 0,005 sans chute du F1 micro calibré > 0,01 ; écarter si l'augmentation trop forte fait chuter la macro (signal de destruction d'indices visuels rares).

### II.2 — Benchmark sur un autre modèle (**priorité 2**, justification par les papiers)

**Modèle retenu : DINOv2 ViT-B/14 (`facebook/dinov2-base`), backbone gelé en première passe.**

- **Pourquoi ce modèle (et pas un autre ConvNeXt) [3,4] :**
  - *Changement de paradigme de pré-entraînement* : DINOv2 (Oquab et al., 2023/2024) est entraîné en **auto-supervisé** sur 142 M d'images curées, sans labels ImageNet [3]. ConvNeXt-Base [1] est supervisé ImageNet-1K. Comparer les deux teste si la difficulté du problème vient du backbone ou de la tâche elle-même (pochettes = texture/palette/typographie/composition, peu d'objets ImageNet).
  - *Preuve de transférabilité en linear probe* : les auteurs montrent que les features DINOv2 atteignent d'excellents résultats avec un simple classifieur linéaire, sans fine-tuning [3] — exactement notre « Niveau 1 » (tête seule, `src/models.py:91-96`). Le test est donc rapide et peu risqué en VRAM (ViT-B/14, 768D, entrée 224).
  - *Architecture différente* (Vision Transformer [4] vs ConvNet [1]) : un écart de performance sera interprétable, pas un simple effet d'échelle.
- **Protocole prévu (phase A, peu coûteuse) :** backbone **gelé**, même tête (Dropout/Linear 512/GELU), même split, ASL, linear probing sur quelques époques avec early stopping AUC macro val ; preprocessing adapté au modèle (redimensionnement 224, normalisation ImageNet — compatible avec l'actuelle). Phase B (dégel des derniers blocs seulement) uniquement si la phase A est compétitive (ex. macro ≥ 0,70).
- **Optimisation autorisée en phase A (08/12/2026) :** le backbone étant gelé, ses embeddings peuvent être **pré-calculés une seule fois** pour les trois splits (10 645 × 768 en fp16 ≈ 16 Mo) et la tête entraînée ensuite en quelques minutes — extraction estimée : quelques minutes, total phase A < 10 min (voir §II.7). **Restriction :** ce cache n'est valide qu'avec le pipeline d'évaluation (sans augmentation) ; si II.1 a déjà produit un vainqueur augmenté, la phase A devient un benchmark de features vs EXP-CV-04 (non augmenté), pas une comparaison directe au vainqueur II.1 — le préciser dans l'entrée d'expérience.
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
| 1 | II.1 Augmentations légères (ASL) | 1 | ~35–45 min train (+ évaluation) | Garder si macro test ≥ 0,753 |
| 2 | II.2 DINOv2-B gelé (ASL), phase A | 1 (rapide) | ~10–20 min en boucle ; < 10 min avec cache d'embeddings | Phase B seulement si macro ≥ 0,70 |
| 4 | II.4 Réglage ASL fin (1–2 variantes) | 1–2 | ~28 min l'unité | Garder si macro val puis test ≥ référence |
| — | Total | **3–4 runs** | **~1 h 45–2 h 15 de calcul séquentiel**, hors UMAP | Chaque run : entrée EXP-CV-NN avant/après |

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

- **Budget total du plan (II.1→II.4) : ~1 h 45–2 h 15 de calcul séquentiel** tenant en une session, hors génération UMAP.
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

---

*Fin de version du 08/12/2026. Prochaine entrée à créer : EXP-CV-05 (à ouvrir avant le premier run du plan II.1).*
