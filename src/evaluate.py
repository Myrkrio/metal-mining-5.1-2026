import json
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


def _safe_auc(y_true_col, y_score_col):
    if len(np.unique(y_true_col)) < 2:
        return np.nan
    return float(roc_auc_score(y_true_col, y_score_col))


def _collect_probs_and_targets(model, loader, device):
    """Extrait les probabilités sigmoïdes et les cibles binaires multi-labels."""
    all_scores = []
    all_targets = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                logits = model(images)
            probs = torch.sigmoid(logits).float().cpu().numpy()
            all_scores.append(probs)
            all_targets.append(targets.numpy())

    return np.concatenate(all_scores, axis=0), np.concatenate(all_targets, axis=0).astype(int)


def find_best_thresholds_per_class(
    y_true_val,
    y_scores_val,
    min_thresh=0.10,
    max_thresh=0.80,
    step=0.02,
    min_positives=3,
    default_thresh=0.50,
):
    """
    Trouve le seuil optimal t_c maximisant le F1-score pour chaque classe c
    sur le set de validation.
    - Conserve `default_thresh` si une classe a moins de `min_positives` exemples positifs.
    """
    num_classes = y_true_val.shape[1]
    candidate_thresholds = np.arange(min_thresh, max_thresh + 1e-9, step)
    best_thresholds = np.full(num_classes, default_thresh, dtype=np.float64)

    for c in range(num_classes):
        y_t = y_true_val[:, c]
        if int(y_t.sum()) < min_positives:
            continue

        y_s = y_scores_val[:, c]
        best_f1 = -1.0
        best_t = default_thresh

        for t in candidate_thresholds:
            y_p = (y_s >= t).astype(int)
            score = f1_score(y_t, y_p, zero_division=0)
            if score > best_f1 or (np.isclose(score, best_f1) and abs(t - 0.5) < abs(best_t - 0.5)):
                best_f1 = score
                best_t = float(t)

        best_thresholds[c] = best_t

    return best_thresholds


def build_multilabel_conditional_matrix_pct(y_true_bin, y_pred_bin, indices):
    """
    Calcule une matrice normalisée par ligne (en %) adaptée au multi-label :
    Pour chaque genre vrai `i` (ligne), quel % d'albums ayant le genre `i`
    reçoit la prédiction `j` (colonne).
    - Sur la diagonale (i == j) : Rappel (%) du genre i.
    - Hors diagonale (i != j) : % de fois où la colonne j est prédite quand la ligne i est vraie.
    """
    k = len(indices)
    mat_pct = np.zeros((k, k), dtype=np.float64)

    for r, g_true in enumerate(indices):
        true_mask = y_true_bin[:, g_true] == 1
        n_true = int(true_mask.sum())
        if n_true == 0:
            continue
        for c, g_pred in enumerate(indices):
            mat_pct[r, c] = (y_pred_bin[true_mask, g_pred] == 1).mean() * 100.0

    return mat_pct


def plot_multilabel_conditional_pct(
    y_true_bin,
    y_pred_bin,
    all_genres,
    top_k=15,
    title_suffix="",
    output_path="./results/confusion_matrix_multilabel_pct_fixed.png",
):
    """Génère une heatmap multi-label en pourcentages sur les Top-K genres les plus fréquents."""
    supports = y_true_bin.sum(axis=0)
    k = min(top_k, len(all_genres))
    top_indices = np.argsort(supports)[::-1][:k]
    genre_labels = [all_genres[i] for i in top_indices]
    y_labels = [f"{all_genres[i]} (n={int(supports[i])})" for i in top_indices]

    mat_pct = build_multilabel_conditional_matrix_pct(y_true_bin, y_pred_bin, top_indices)

    plt.figure(figsize=(12, 9.5))
    ax = sns.heatmap(
        mat_pct,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=100.0,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "% d'albums de la ligne prédits à 1 pour la colonne"},
        xticklabels=genre_labels,
        yticklabels=y_labels,
    )
    ax.set_xlabel("Genre prédit (seuil binaire)")
    ax.set_ylabel("Genre vrai présent (n = support réel de la ligne)")
    ax.set_title(
        f"Taux de prédiction (%) par genre réel — Top {k} Genres{title_suffix}\n"
        "(Diagonale = Rappel % | Hors diagonale = % de co-prédiction sur la population de la ligne)"
    )
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Matrice multi-label (%) sauvegardée sous : {output_path}")


def plot_metrics_comparison_bars(
    y_true_bin,
    y_pred_fixed,
    y_pred_calib,
    all_genres,
    top_k=15,
    output_path="./results/metrics_calibrated_bars.png",
):
    """
    Affiche un graphique en barres horizontales comparant F1, Précision et Rappel (%)
    avec les seuils calibrés sur les Top-K genres (avec rappel du F1 au seuil 0.50).
    """
    supports = y_true_bin.sum(axis=0)
    k = min(top_k, len(all_genres))
    top_indices = np.argsort(supports)[::-1][:k][::-1]  # Ordre croissant pour affichage de bas en haut

    genres_lbl = [f"{all_genres[i]} (n={int(supports[i])})" for i in top_indices]
    f1_fix_pct = [f1_score(y_true_bin[:, i], y_pred_fixed[:, i], zero_division=0) * 100.0 for i in top_indices]
    f1_cal_pct = [f1_score(y_true_bin[:, i], y_pred_calib[:, i], zero_division=0) * 100.0 for i in top_indices]
    prec_cal_pct = [precision_score(y_true_bin[:, i], y_pred_calib[:, i], zero_division=0) * 100.0 for i in top_indices]
    rec_cal_pct = [recall_score(y_true_bin[:, i], y_pred_calib[:, i], zero_division=0) * 100.0 for i in top_indices]

    y = np.arange(k)
    height = 0.22

    fig, ax = plt.subplots(figsize=(12, 8.5))
    ax.barh(y + 1.5 * height, f1_cal_pct, height, label="F1 calibré (%)", color="#2b8cbe")
    ax.barh(y + 0.5 * height, prec_cal_pct, height, label="Précision calibrée (%)", color="#7bccc4")
    ax.barh(y - 0.5 * height, rec_cal_pct, height, label="Rappel calibré (%)", color="#f03b20")
    ax.barh(y - 1.5 * height, f1_fix_pct, height, label="F1 seuil 0.50 (%)", color="#bdbdbd")

    ax.set_yticks(y)
    ax.set_yticklabels(genres_lbl)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Score (%)")
    ax.set_title(f"Performances par genre avec seuils calibrés vs F1 seuil 0.50 — Top {k} Genres")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Graphique en barres (seuils calibrés) sauvegardé sous : {output_path}")


def evaluate_model(
    json_path="data/dataset_ml.json",
    model_path="./results/best_model.pth",
    thresholds_out_path="./results/best_thresholds.json",
    threshold=0.5,
    top_k=15,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du périphérique : {device}")

    print("Chargement des données de validation et de test...")
    _, val_ds, test_ds, all_genres = get_dataloaders(json_path=json_path, batch_size=32)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

    print(f"Nombre total de classes : {len(all_genres)}")

    model = get_model(architecture="convnext-base", num_classes=len(all_genres)).to(device)

    if not os.path.exists(model_path):
        print(f"Erreur : Aucun poids sauvegardé trouvé à {model_path}.")
        return

    os.makedirs("./results", exist_ok=True)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # --- 1. Calibration des seuils sur la Validation ---
    print("\nCalibration des seuils par genre sur le set de Validation...")
    val_scores, val_targets_ml = _collect_probs_and_targets(model, val_loader, device)
    best_thresholds = find_best_thresholds_per_class(
        val_targets_ml,
        val_scores,
        min_thresh=0.10,
        max_thresh=0.80,
        step=0.02,
        min_positives=3,
        default_thresh=threshold,
    )

    with open(thresholds_out_path, "w", encoding="utf-8") as f:
        json.dump(
            {genre: round(float(best_thresholds[i]), 4) for i, genre in enumerate(all_genres)},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Seuils calibrés sauvegardés sous : {thresholds_out_path}")

    # --- 2. Évaluation sur le set de Test ---
    print("\nÉvaluation sur le set de Test...")
    all_scores, all_targets_ml = _collect_probs_and_targets(model, test_loader, device)
    y_pred_fixed = (all_scores >= threshold).astype(int)
    y_pred_calib = (all_scores >= best_thresholds[None, :]).astype(int)

    # --- 3. Courbe ROC / AUC micro, macro, weighted ---
    fpr, tpr, _ = roc_curve(all_targets_ml.ravel(), all_scores.ravel())
    roc_auc_micro = auc(fpr, tpr)

    supports = all_targets_ml.sum(axis=0)
    per_genre_auc = np.array(
        [_safe_auc(all_targets_ml[:, idx], all_scores[:, idx]) for idx in range(len(all_genres))]
    )
    valid_mask = ~np.isnan(per_genre_auc)
    auc_macro_clean = float(np.mean(per_genre_auc[valid_mask])) if valid_mask.any() else np.nan
    auc_weighted_clean = (
        float(np.average(per_genre_auc[valid_mask], weights=supports[valid_mask]))
        if valid_mask.any() and supports[valid_mask].sum() > 0
        else np.nan
    )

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
    plt.close()
    print("Courbe ROC/AUC sauvegardée sous : ./results/roc_auc_metric.png")

    # --- 4. Classification report (seuil fixe vs seuils calibrés) ---
    metrics_helper = SklearnMetrics()
    print("\n" + "=" * 80)
    print(f"CLASSIFICATION REPORT — SEUIL FIXE ({threshold:.2f})")
    print("=" * 80)
    print(metrics_helper.classification_report(all_targets_ml, y_pred_fixed, target_names=all_genres))

    print("\n" + "=" * 80)
    print("CLASSIFICATION REPORT — SEUILS CALIBRÉS PAR GENRE (VAL)")
    print("=" * 80)
    print(metrics_helper.classification_report(all_targets_ml, y_pred_calib, target_names=all_genres))

    # --- 5. Comparaison détaillée par genre ---
    print("\n" + "=" * 98)
    print(f"COMPARAISON PAR GENRE SUR LE TEST : SEUIL FIXE ({threshold:.2f}) vs SEUIL CALIBRÉ (VAL)")
    print("=" * 98)
    print(
        f"{'Genre':<20} | {'Supp':>4} | {'AUC':>5} | {'Seuil':>5} | "
        f"{'F1(0.5)':>7} | {'F1(cal)':>7} | {'Prec(cal)':>9} | {'Rec(cal)':>8}"
    )
    print("-" * 98)

    for idx, genre in enumerate(all_genres):
        y_t = all_targets_ml[:, idx]
        auc_str = f"{per_genre_auc[idx]:>5.3f}" if not np.isnan(per_genre_auc[idx]) else "  N/A"
        f1_fix = f1_score(y_t, y_pred_fixed[:, idx], zero_division=0)
        f1_cal = f1_score(y_t, y_pred_calib[:, idx], zero_division=0)
        prec_cal = precision_score(y_t, y_pred_calib[:, idx], zero_division=0)
        rec_cal = recall_score(y_t, y_pred_calib[:, idx], zero_division=0)
        print(
            f"{genre:<20} | {int(y_t.sum()):>4} | {auc_str} | {best_thresholds[idx]:>5.2f} | "
            f"{f1_fix:>7.3f} | {f1_cal:>7.3f} | {prec_cal:>9.3f} | {rec_cal:>8.3f}"
        )

    # --- 6. Tableau récapitulatif des métriques globales ---
    print("\n" + "=" * 92)
    print(f"RÉSUMÉ GLOBAL SUR LE TEST : SEUIL FIXE ({threshold:.2f}) vs SEUILS CALIBRÉS")
    print("=" * 92)
    print(
        f"{'Moyenne':<10} | {'F1 (0.50)':>9} | {'F1 (calib)':>10} | "
        f"{'Prec (calib)':>12} | {'Rec (calib)':>11} | {'AUC-ROC':>8}"
    )
    print("-" * 92)

    auc_by_avg = {
        "micro": roc_auc_micro,
        "macro": auc_macro_clean,
        "weighted": auc_weighted_clean,
        "samples": np.nan,
    }
    for avg in ["micro", "macro", "weighted", "samples"]:
        f1_fix = f1_score(all_targets_ml, y_pred_fixed, average=avg, zero_division=0)
        f1_cal = f1_score(all_targets_ml, y_pred_calib, average=avg, zero_division=0)
        p_cal = precision_score(all_targets_ml, y_pred_calib, average=avg, zero_division=0)
        r_cal = recall_score(all_targets_ml, y_pred_calib, average=avg, zero_division=0)
        auc_val = auc_by_avg[avg]
        auc_str = f"{auc_val:>8.3f}" if not np.isnan(auc_val) else "     N/A"
        print(
            f"{avg:<10} | {f1_fix:>9.3f} | {f1_cal:>10.3f} | "
            f"{p_cal:>12.3f} | {r_cal:>11.3f} | {auc_str}"
        )

    # --- 7. Graphiques : matrice conditionnelle (%) au seuil fixe + barres comparatives calibrées ---
    plot_multilabel_conditional_pct(
        all_targets_ml,
        y_pred_fixed,
        all_genres,
        top_k=top_k,
        title_suffix=f" (seuil={threshold:.2f})",
        output_path="./results/confusion_matrix_multilabel_pct_fixed.png",
    )
    plot_metrics_comparison_bars(
        all_targets_ml,
        y_pred_fixed,
        y_pred_calib,
        all_genres,
        top_k=top_k,
        output_path="./results/metrics_calibrated_bars.png",
    )


if __name__ == "__main__":
    evaluate_model()