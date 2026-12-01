import os
from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from dataset import get_dataloaders
from models import get_model


class Metrics(ABC):
    """Interface commune pour les métriques d'évaluation."""

    @abstractmethod
    def confusion_matrix(self, y_true, y_pred, labels=None):
        """Retourne la matrice de confusion."""

    @abstractmethod
    def classification_report(self, y_true, y_pred, target_names=None):
        """Retourne les mesures precision, recall et F1."""

    @abstractmethod
    def roc_auc(self, y_true, y_score):
        """Calcule l'AUC ROC."""


class SklearnMetrics(Metrics):
    """Implémentation des métriques via scikit-learn."""

    def confusion_matrix(self, y_true, y_pred, labels=None):
        return confusion_matrix(y_true, y_pred, labels=labels)

    def classification_report(self, y_true, y_pred, target_names=None):
        return classification_report(
            y_true,
            y_pred,
            target_names=target_names,
            zero_division=0,
        )

    def roc_auc(self, y_true, y_score):
        try:
            return roc_auc_score(y_true, y_score, multi_class="ovr")
        except (ValueError, TypeError):
            return roc_auc_score(y_true, y_score)


def evaluate_model(threshold=0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du périphérique : {device}")

    print("Chargement des données de test...")
    _, _, test_ds, all_genres = get_dataloaders(json_path="data/dataset_ml.json", batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

    print(f"Nombre total de classes : {len(all_genres)}")

    model = get_model(architecture="convnext-base", num_classes=len(all_genres)).to(device)

    model_path = "./results/best_model.pth"
    if not os.path.exists(model_path):
        print(f"Erreur : Aucun poids sauvegardé trouvé à {model_path}. Lance d'abord l'entraînement.")
        return

    os.makedirs("./results", exist_ok=True)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds = []
    all_trues = []
    all_scores = []
    all_targets_ml = []

    print("\nÉvaluation sur le set de Test...")
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(images)
            probs = torch.sigmoid(logits).float().cpu().numpy()
            targets_np = targets.numpy()

            all_scores.append(probs)
            all_targets_ml.append(targets_np)

            # Vue mono-label (top-1) conservée pour la matrice de confusion / analyse rapide
            predicted_indices = np.argmax(probs, axis=1)
            for i, pred_idx in enumerate(predicted_indices):
                true_indices = np.where(targets_np[i] == 1.0)[0]
                true_idx = int(true_indices[0]) if len(true_indices) > 0 else 0

                all_preds.append(int(pred_idx))
                all_trues.append(true_idx)

    all_preds = np.array(all_preds)
    all_trues = np.array(all_trues)
    all_scores = np.concatenate(all_scores, axis=0)
    all_targets_ml = np.concatenate(all_targets_ml, axis=0)

    # --- AUC-ROC multi-label (micro + macro sans NaN) ---
    fpr, tpr, _ = roc_curve(all_targets_ml.ravel(), all_scores.ravel())
    roc_auc_micro = auc(fpr, tpr)

    per_genre_auc = {}
    for idx, genre in enumerate(all_genres):
        y_t = all_targets_ml[:, idx]
        y_s = all_scores[:, idx]
        if len(np.unique(y_t)) < 2:
            per_genre_auc[genre] = np.nan
        else:
            per_genre_auc[genre] = float(roc_auc_score(y_t, y_s))

    valid_aucs = [v for v in per_genre_auc.values() if not np.isnan(v)]
    auc_macro_clean = float(np.mean(valid_aucs)) if valid_aucs else np.nan

    plt.figure(figsize=(8, 7))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"Courbe ROC micro (AUC = {roc_auc_micro:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Classifier aléatoire")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title("Courbe ROC micro-moyenne")
    plt.text(
        0.55,
        0.10,
        f"AUC macro (valides) = {auc_macro_clean:.3f}\nAUC ROC micro = {roc_auc_micro:.3f}",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("./results/roc_auc_metric.png", dpi=300)
    print("\nMétrique ROC/AUC affichée et sauvegardée sous : ./results/roc_auc_metric.png")
    plt.close()

    # --- Métriques détaillées par genre (AUC-ROC, F1, Précision, Rappel au seuil `threshold`) ---
    y_pred_bin = (all_scores >= threshold).astype(int)
    print("\n" + "=" * 75)
    print(f"MÉTRIQUES MULTI-LABEL PAR GENRE (seuil = {threshold:.2f})")
    print("=" * 75)
    print(f"{'Genre':<22} | {'Support':>7} | {'AUC-ROC':>7} | {'F1':>6} | {'Prec':>6} | {'Rec':>6}")
    print("-" * 75)

    for idx, genre in enumerate(all_genres):
        y_t = all_targets_ml[:, idx].astype(int)
        y_p = y_pred_bin[:, idx]
        support = int(y_t.sum())
        g_auc = per_genre_auc[genre]
        g_f1 = f1_score(y_t, y_p, zero_division=0)
        g_prec = precision_score(y_t, y_p, zero_division=0)
        g_rec = recall_score(y_t, y_p, zero_division=0)
        auc_str = f"{g_auc:.3f}" if not np.isnan(g_auc) else "  N/A"
        print(f"{genre:<22} | {support:>7} | {auc_str:>7} | {g_f1:>6.3f} | {g_prec:>6.3f} | {g_rec:>6.3f}")

    print(f"\nAUC macro moyenne sur {len(valid_aucs)}/{len(all_genres)} genres : {auc_macro_clean:.3f}")
    print(
        f"F1 micro global (seuil={threshold:.2f}) : "
        f"{f1_score(all_targets_ml, y_pred_bin, average='micro', zero_division=0):.3f}"
    )

    # 1. Analyse ciblée pour les genres clés (Death, Black, Heavy)
    target_keywords = ["death", "black", "heavy"]
    print("\n" + "=" * 60)
    print("PERFORMANCES SUR LES GENRES CLÉS (DIAGONALE)")
    print("=" * 60)

    for kw in target_keywords:
        matching_indices = [i for i, g in enumerate(all_genres) if kw in g.lower()]
        if not matching_indices:
            print(f"Aucun genre trouvé pour le mot-clé : '{kw}'")
            continue

        print(f"\n--- Résultats pour les genres contenant '{kw.upper()}' ---")
        for idx in matching_indices[:5]:
            genre_name = all_genres[idx]
            mask = all_trues == idx
            total_real = mask.sum()
            if total_real > 0:
                correct = (all_preds[mask] == idx).sum()
                accuracy_genre = (correct / total_real) * 100
                print(f"  • {genre_name} : {correct}/{total_real} bien prédits ({accuracy_genre:.1f}%)")
            else:
                print(f"  • {genre_name} : 0 exemple dans le set de test")

    # 2. Génération d'une matrice filtrée pour les top genres les plus fréquents dans le test
    counts = np.bincount(all_trues, minlength=len(all_genres))
    top_k = min(15, len(all_genres))
    top_indices = np.argsort(counts)[-top_k:][::-1]
    top_genres = [all_genres[i] for i in top_indices]

    filter_mask = np.isin(all_trues, top_indices)
    if filter_mask.sum() > 0:
        cm_filtered = confusion_matrix(all_trues[filter_mask], all_preds[filter_mask], labels=top_indices)

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm_filtered,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=top_genres,
            yticklabels=top_genres,
        )
        plt.xlabel("Prédictions")
        plt.ylabel("Vérité Terrain")
        plt.title(f"Matrice de Confusion (Top {top_k} Genres Principaux)")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        output_filtered = "./results/confusion_matrix_top15.png"
        plt.savefig(output_filtered, dpi=300)
        print(f"\nMatrice de confusion ciblée (Top {top_k}) sauvegardée sous : {output_filtered}")
        plt.close()


if __name__ == "__main__":
    evaluate_model()