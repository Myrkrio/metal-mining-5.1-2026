"""
Entraînement ConvNeXt-Base (EXP-CV-03/04/05, puis re-baselines EXP-CV-14/18).

Protocole (voir les entrées correspondantes de `CAHIER_DE_RECHERCHE.md`) :
linear probing de la tête pendant les époques 1-3 (LR 1e-4), puis dégel
complet du backbone à partir de l'époque 4 (LR 5e-6), 15 époques maximum,
early stopping de patience 3 sur l'AUC-ROC macro de validation, meilleur
modèle sauvegardé dans ``./results/best_model.pth``.

La fonction de perte est sélectionnable en tête de `train_model` :
``"asymmetric"`` (par défaut, `AsymmetricLoss`), ``"bce"`` ou
``"bce_pos_weight"`` (BCE pondérée adoucie, utilitaire `compute_pos_weights`).
Le dataset est fixé par le chemin ``json_path`` passé à `get_dataloaders`
(actuellement le dataset Discogs nettoyé) : changer de définition de labels
revient à changer cette seule chaîne, le corps du protocole restant identique.

Lancement depuis la racine du dépôt (``src/`` n'est pas un package) :
``python src/train.py``.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import get_dataloaders
from models import build_optimizer, get_model, unfreeze_layers
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import numpy as np

from asymmetric_loss_multi import AsymmetricLoss


def compute_pos_weights(train_ds, device, max_weight=10.0):
    """Calcule un pos_weight adouci par classe a partir du train set uniquement."""
    targets_list = []
    for _, target in train_ds:
        t = target.detach().cpu().numpy() if torch.is_tensor(target) else np.asarray(target)
        targets_list.append(t)

    targets_arr = np.vstack(targets_list).astype(np.float32)
    n_samples = targets_arr.shape[0]
    pos_counts = targets_arr.sum(axis=0)
    neg_counts = n_samples - pos_counts

    safe_pos = np.maximum(pos_counts, 1.0)
    raw_weights = neg_counts / safe_pos

    smoothed_weights = np.clip(np.sqrt(raw_weights), 1.0, max_weight)
    smoothed_weights[pos_counts == 0] = 1.0

    return torch.tensor(smoothed_weights, dtype=torch.float32, device=device)



def train_model():
    """Boucle d'entraînement complète ConvNeXt (train + validation par époque).

    L'AUC-ROC macro de validation est calculée à chaque époque ; le modèle
    de la meilleure époque est sauvegardé, et l'entraînement s'arrête après
    ``patience`` époques sans amélioration (early stopping).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du peripherique : {device}")

    batch_size = 32
    epochs = 15
    patience = 3
    architecture = "convnext-base"
    unfreeze_epoch = 3  # Passage au level 3 au debut de l'epoque 4 (0-indexed)

    # Fonction de perte multi-label, pour comparer les variantes :
    #   "asymmetric"     -> AsymmetricLoss (genre desequilibre 74x, cf. results/balance_analysis.json)
    #   "bce"            -> BCEWithLogitsLoss standard (baseline historique)
    #   "bce_pos_weight" -> BCEWithLogitsLoss avec pos_weight adouci (sqrt, cap 10)
    loss_type = "asymmetric"
    gamma_pos = 1.0    # AsymmetricLoss : ponderation des positifs
    gamma_neg = 4.0    # AsymmetricLoss : ponderation des negatifs
    clip_neg = 0.05    # AsymmetricLoss : probability shifting des negatifs

    print("Chargement des donnees (Split 80/10/10)...")
    train_ds, val_ds, test_ds, all_genres = get_dataloaders(
        json_path="data/dataset_discogs_cleaned.json", batch_size=batch_size
    )

    # EXP-CV-05 : workers train 2 -> 4 pour absorber les augmentations PIL (infra, pas une variable modele).
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    num_classes = len(all_genres)
    print(f"Nombre de classes cibles (genres uniques) : {num_classes}")

    model = get_model(
        architecture=architecture,
        num_classes=num_classes,
        dropout=0.3,
    ).to(device)

    if loss_type == "asymmetric":
        criterion = AsymmetricLoss(gamma_pos=gamma_pos, gamma_neg=gamma_neg, clip=clip_neg)
        print(f"Utilisation d'AsymmetricLoss (gamma_pos={gamma_pos}, gamma_neg={gamma_neg}, clip={clip_neg})")
    elif loss_type == "bce_pos_weight":
        pos_weight = compute_pos_weights(train_ds, device=device, max_weight=10.0)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print("Utilisation de BCEWithLogitsLoss avec pos_weight")
    else:
        criterion = nn.BCEWithLogitsLoss()
        print("Utilisation de BCEWithLogitsLoss standard (sans ponderation)")

    # Level 1 : seule la tete personnalisee est entrainable
    optimizer = build_optimizer(model, lr=1e-4)

    best_val_auc = 0.0
    patience_counter = 0

    print("\nDemarrage de l'entrainement multi-label...")
    for epoch in range(epochs):
        if epoch == unfreeze_epoch:
            unfreeze_layers(model, architecture=architecture, level=3)  # Degel complet du backbone
            # Level 2 : On peut ajuster le taux d'apprentissage pour le degel partiel
            optimizer = build_optimizer(model, lr=5e-6)

        # --- Phase d'entraînement de l'époque (augmentations côté dataset) ---
        model.train()
        train_loss = 0.0

        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            images, targets = images.to(device), targets.to(device).float()

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        epoch_train_loss = train_loss / len(train_ds)

        # Phase de validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []

        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device).float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(images)
                    loss = criterion(logits, targets)
                val_loss += loss.item() * images.size(0)

                preds = torch.sigmoid(logits.float()).cpu().numpy()
                val_preds.append(preds)
                val_targets.append(targets.cpu().numpy())

        epoch_val_loss = val_loss / len(val_ds)

        val_preds = np.vstack(val_preds)
        val_targets = np.vstack(val_targets)

        # Sélection du modèle sur l'AUC macro validation (moyenne non pondérée
        # des AUC par genre) : c'est la métrique primaire du cahier, car elle
        # ne favorise pas les genres fréquents comme la micro-moyenne.
        try:
            epoch_val_auc = roc_auc_score(val_targets, val_preds, average="macro")
        except ValueError:
            epoch_val_auc = 0.0

        print(
            f"Epoch {epoch+1} | Train Loss: {epoch_train_loss:.4f} | "
            f"Val Loss: {epoch_val_loss:.4f} | Val AUC-ROC: {epoch_val_auc:.4f}"
        )

        if epoch_val_auc > best_val_auc:
            best_val_auc = epoch_val_auc
            patience_counter = 0
            torch.save(model.state_dict(), "./results/best_model.pth")
            print("Sauvegarde du meilleur modele (best_model.pth) suite a une amelioration de l'AUC-ROC.")
        else:
            patience_counter += 1
            print(f"Pas d'amelioration de l'AUC-ROC de validation ({patience_counter}/{patience})")
            if patience_counter >= patience:
                print("Early stopping declenche : arret anticipe de l'entrainement.")
                break

    print("\nEntrainement termine avec succes !")


if __name__ == "__main__":
    train_model()