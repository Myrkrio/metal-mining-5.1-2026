"""EXP-CV-07 (II.2 phase B) : DINOv2 ViT-B/14, tete + dernier bloc degeles.

Protocole identique a EXP-CV-06 phase A (voir CAHIER_DE_RECHERCHE.md,
entree EXP-CV-07) : split 42, augmentations train uniquement (dataset.py),
AsymmetricLoss, batch 32, AdamW wd=1e-2, AMP bfloat16, LR 1e-4 constant,
15 epoques max, patience 3 sur l'AUC macro validation.
Seule variable vs EXP-CV-06 : le bloc 12/12 de l'encodeur DINOv2 est
degele (niveau 2) des le debut du run, en plus de la tete personnalisee ;
les blocs 1-11 restent geles.

Sauvegarde le meilleur modele dans ./results/best_model_dinov2_phaseb.pth
(sans ecraser EXP-CV-05 ni la phase A).
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from dataset import get_dataloaders
from models import build_optimizer, get_model, unfreeze_layers
from asymmetric_loss_multi import AsymmetricLoss



def train_model():
    """Entraînement phase B : dégel du seul dernier bloc ViT dès le départ.

    Un seul optimiseur à LR constant est utilisé, car l'ensemble dégelé est
    fixe pendant tout le run ; la sélection du modèle suit le protocole
    commun (AUC macro validation, patience 3).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du peripherique : {device}")

    batch_size = 32
    epochs = 15
    patience = 3
    architecture = "dinov2-base"  # phase B : tete + dernier bloc degeles (level 2)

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

    # Phase B : degel du dernier bloc ViT (bloc 12/12) en plus de la tete.
    unfreeze_layers(model, architecture=architecture, level=2)
    n_backbone_trainable = sum(
        1 for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone")
    )
    print(f"Tenseurs backbone entrainables (bloc 12) : {n_backbone_trainable}")

    criterion = AsymmetricLoss(gamma_pos=gamma_pos, gamma_neg=gamma_neg, clip=clip_neg)
    print(f"Utilisation d'AsymmetricLoss (gamma_pos={gamma_pos}, gamma_neg={gamma_neg}, clip={clip_neg})")
    print("Backbone DINOv2 : blocs 1-11 geles, bloc 12 + tete entrainables.")

    optimizer = build_optimizer(model, lr=1e-4)

    best_val_auc = 0.0
    patience_counter = 0

    print("\nDemarrage de l'entrainement multi-label (DINOv2 phase B, bloc 12 degel)...")
    for epoch in range(epochs):
        # --- Époque d'entraînement (tête + bloc 12, blocs 1-11 gelés) ---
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
            torch.save(model.state_dict(), "./results/best_model_dinov2_phaseb.pth")
            print("Sauvegarde du meilleur modele (best_model_dinov2_phaseb.pth) suite a une amelioration de l'AUC-ROC.")
        else:
            patience_counter += 1
            print(f"Pas d'amelioration de l'AUC-ROC de validation ({patience_counter}/{patience})")
            if patience_counter >= patience:
                print("Early stopping declenche : arret anticipe de l'entrainement.")
                break

    print("\nEntrainement termine avec succes !")


if __name__ == "__main__":
    train_model()
