"""EXP-CV-09 : DINOv2 ViT-B/14, tete + 4 derniers blocs degeles (9-12).

Protocole identique a EXP-CV-07 phase B (voir CAHIER_DE_RECHERCHE.md,
entree EXP-CV-09) : split 42, augmentations train uniquement (dataset.py),
AsymmetricLoss, batch 32, AdamW wd=1e-2, AMP bfloat16, LR 1e-4 constant,
15 epoques max, patience 3 sur l'AUC macro validation.
Seule variable vs EXP-CV-07 : les blocs 9-12 sont degeles (au lieu du seul
bloc 12) ; les blocs 1-8 et l'embedding de patchs restent geles.
(Vs EXP-CV-08 full FT echoue : la profondeur intermediaire teste ici.)

Sauvegarde le meilleur modele dans ./results/best_model_dinov2_4blocks.pth
(sans ecraser la reference EXP-CV-07 dans results/best_model.pth).
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from dataset import get_dataloaders
from models import build_optimizer, get_model, unfreeze_last_n_blocks
from asymmetric_loss_multi import AsymmetricLoss



def train_model():
    """Entraînement avec dégel des 4 derniers blocs ViT dès le départ.

    Un seul optimiseur à LR constant est utilisé, car l'ensemble dégelé est
    fixe pendant tout le run ; la sélection du modèle suit le protocole
    commun (AUC macro validation, patience 3).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du peripherique : {device}")

    batch_size = 32
    epochs = 15
    patience = 3
    architecture = "dinov2-base"  # EXP-CV-09 : tete + blocs 9-12 degeles

    gamma_pos = 1.0
    gamma_neg = 4.0
    clip_neg = 0.05

    print("Chargement des donnees (Split 80/10/10)...")
    train_ds, val_ds, test_ds, all_genres = get_dataloaders(
        json_path="data/dataset_discogs_cleaned.json", batch_size=batch_size
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    num_classes = len(all_genres)
    print(f"Nombre de classes cibles (genres uniques) : {num_classes}")

    model = get_model(
        architecture=architecture,
        num_classes=num_classes,
        dropout=0.3,
    ).to(device)

    # EXP-CV-09 : degel des 4 derniers blocs ViT (9-12) en plus de la tete.
    unfreeze_last_n_blocks(model, architecture=architecture, n_blocks=4)
    n_trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(f"Parametres entrainables : {n_trainable / 1e6:.1f} M (tete + blocs 9-12)")

    criterion = AsymmetricLoss(gamma_pos=gamma_pos, gamma_neg=gamma_neg, clip=clip_neg)
    print(f"Utilisation d'AsymmetricLoss (gamma_pos={gamma_pos}, gamma_neg={gamma_neg}, clip={clip_neg})")
    print("Backbone DINOv2 : blocs 1-8 geles, blocs 9-12 + tete entrainables.")

    optimizer = build_optimizer(model, lr=1e-4)

    best_val_auc = 0.0
    patience_counter = 0

    print("\nDemarrage de l'entrainement multi-label (DINOv2, 4 derniers blocs degeles)...")
    for epoch in range(epochs):
        # --- Époque d'entraînement (tête + blocs 9-12, blocs 1-8 gelés) ---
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

        # AUC macro validation : métrique de sélection du meilleur modèle.
        val_preds = np.vstack(val_preds)
        val_targets = np.vstack(val_targets)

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
            torch.save(model.state_dict(), "./results/best_model_dinov2_4blocks.pth")
            print("Sauvegarde du meilleur modele (best_model_dinov2_4blocks.pth) suite a une amelioration de l'AUC-ROC.")
        else:
            patience_counter += 1
            print(f"Pas d'amelioration de l'AUC-ROC de validation ({patience_counter}/{patience})")
            if patience_counter >= patience:
                print("Early stopping declenche : arret anticipe de l'entrainement.")
                break

    print("\nEntrainement termine avec succes !")


if __name__ == "__main__":
    train_model()
