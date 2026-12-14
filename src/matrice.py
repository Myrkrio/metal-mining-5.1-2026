"""
Script autonome hérité d'évaluation : ROC multi-label et matrice de confusion.

Ce fichier est une variante ancienne et partielle de ``src/evaluate.py`` : il
calcule l'AUC-ROC micro et macro (macro nettoyée des genres sans les deux
classes en test) et une matrice de confusion mono-label « top-1 » (genre le
plus probable), qui réduit chaque pochette multi-label à une seule classe.
Il n'est importé par aucun autre module du projet et le protocole de
référence reste ``src/evaluate.py`` (seuils fixe et calibrés, métriques
multi-label complètes) ; ce script est conservé tel quel dans le dépôt.

Point d'entrée : `evaluate_model(threshold=0.5)`, avec chemins codés en dur
(dataset ``data/dataset_ml.json``, checkpoint ``./results/best_model.pth``,
architecture ``convnext-base``). Lancement depuis la racine :
``python src/matrice.py``.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from torch.utils.data import DataLoader

from dataset import get_dataloaders
from models import get_model
from evaluate import _collect_probs_and_targets, _safe_auc


def evaluate_model(threshold=0.5):
    """Évalue le checkpoint courant sur le test : ROC et matrice top-1.

    Contrairement à ``src/evaluate.py``, aucun seuil calibré n'est calculé :
    le seuil fixe ``threshold`` sert aux métriques par genre, et la matrice
    de confusion utilise l'argmax des probabilités (vue mono-label).
    """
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

    print("\n?valuation sur le set de Test...")
    all_scores, all_targets_ml = _collect_probs_and_targets(model, test_loader, device)

    # Vue mono-label (top-1) conserv?e pour la matrice de confusion / analyse rapide :
    # pr?diction = genre le plus probable ; v?rit? = premier genre actif de la pochette (0 si aucun).
    all_preds = np.argmax(all_scores, axis=1)
    all_trues = np.argmax(all_targets_ml, axis=1)

    # --- AUC-ROC multi-label (micro + macro sans NaN) ---
    fpr, tpr, _ = roc_curve(all_targets_ml.ravel(), all_scores.ravel())
    roc_auc_micro = auc(fpr, tpr)

    per_genre_auc = {
        genre: _safe_auc(all_targets_ml[:, idx], all_scores[:, idx])
        for idx, genre in enumerate(all_genres)
    }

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
        g_prec, g_rec, g_f1, _ = precision_recall_fscore_support(y_t, y_p, zero_division=0)
        auc_str = f"{g_auc:.3f}" if not np.isnan(g_auc) else "  N/A"
        print(f"{genre:<22} | {support:>7} | {auc_str:>7} | {g_f1:>6.3f} | {g_prec:>6.3f} | {g_rec:>6.3f}")

    print(f"\nAUC macro moyenne sur {len(valid_aucs)}/{len(all_genres)} genres : {auc_macro_clean:.3f}")
    print(
        f"F1 micro global (seuil={threshold:.2f}) : "
        f"{precision_recall_fscore_support(all_targets_ml, y_pred_bin, average='micro', zero_division=0)[2]:.3f}"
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