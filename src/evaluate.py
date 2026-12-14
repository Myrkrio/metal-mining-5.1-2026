"""
Évaluation complète d'un modèle entraîné et figures associées.

`evaluate_model` charge un checkpoint, calibre des seuils par genre sur le
split de validation (`find_best_thresholds_per_class` : grille 0,10-0,80 par
pas de 0,02, F1 maximal, seuil 0,50 conservé sous ``min_positives``), puis
calcule sur le test les AUC-ROC micro/macro/weighted, les rapports de
classification à seuil fixe (0,50) et à seuils calibrés, un tableau par genre
et les figures archivées avec chaque run (courbe ROC, matrices de confusion
multi-label en %, grille 2x2 par genre, barres F1/précision/rappel calibrés).

Les métriques sont écrites dans `./results/` (seuils JSON et PNG) ; la sortie
console complète est ensuite archivée par l'utilisateur du script dans le
dossier d'archive de l'expérience (par exemple
``archives/<run>/evaluate_<run>.txt``). Les paramètres par défaut pointent
sur le dataset courant et le checkpoint ConvNeXt historique : évaluer un
modèle DINOv2 ou un autre dataset demande de passer explicitement
``architecture`` / ``json_path`` / ``model_path`` (voir les entrées du cahier).

`find_best_thresholds_per_class` est aussi réutilisé tel quel par
``src/ensemble_dinov2.py`` pour calibrer les seuils d'ensemble.
"""

import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    auc,
    classification_report,
    f1_score,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from dataset import get_dataloaders
from models import get_model


def _safe_auc(y_true_col, y_score_col):
    """AUC d'un genre ; ``nan`` si le test ne contient qu'une seule classe pour ce genre."""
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


def plot_multilabel_mcm_pct(
    y_true_bin,
    y_pred_bin,
    all_genres,
    top_k=15,
    title_suffix="",
    output_path="./results/mcm_multilabel_pct.png",
):
    """
    Visualise directement `sklearn.metrics.multilabel_confusion_matrix` en % par classe
    sur les Top-K genres :
    - TP (%) = TP / (TP + FN) * 100  (Rappel %)
    - FN (%) = FN / (TP + FN) * 100  (Vrais positifs ratés %)
    - FP (%) = FP / (TN + FP) * 100  (Taux de faux positifs %)
    - TN (%) = TN / (TN + FP) * 100  (Taux de vrais négatifs %)
    """
    mcm = multilabel_confusion_matrix(y_true_bin, y_pred_bin)
    supports = y_true_bin.sum(axis=0)
    k = min(top_k, len(all_genres))
    top_indices = np.argsort(supports)[::-1][:k]

    pct_grid = np.zeros((k, 4), dtype=np.float64)
    annot_grid = np.empty((k, 4), dtype=object)
    y_labels = []

    for r, idx in enumerate(top_indices):
        tn, fp, fn, tp = [int(v) for v in mcm[idx].ravel()]
        pos_total = tp + fn
        neg_total = tn + fp

        tp_pct = (tp / pos_total * 100.0) if pos_total > 0 else 0.0
        fn_pct = (fn / pos_total * 100.0) if pos_total > 0 else 0.0
        fp_pct = (fp / neg_total * 100.0) if neg_total > 0 else 0.0
        tn_pct = (tn / neg_total * 100.0) if neg_total > 0 else 0.0

        pct_grid[r] = [tp_pct, fn_pct, fp_pct, tn_pct]
        annot_grid[r, 0] = f"{tp_pct:.1f}%\n(TP={tp})"
        annot_grid[r, 1] = f"{fn_pct:.1f}%\n(FN={fn})"
        annot_grid[r, 2] = f"{fp_pct:.1f}%\n(FP={fp})"
        annot_grid[r, 3] = f"{tn_pct:.1f}%\n(TN={tn})"
        y_labels.append(f"{all_genres[idx]} (n={pos_total})")

    col_labels = [
        "TP / Rappel (%)\n[sur y_true=1]",
        "FN Ratés (%)\n[sur y_true=1]",
        "FP Faux Pos. (%)\n[sur y_true=0]",
        "TN Vrais Nég. (%)\n[sur y_true=0]",
    ]

    plt.figure(figsize=(11, max(7, 0.55 * k + 2)))
    ax = sns.heatmap(
        pct_grid,
        annot=annot_grid,
        fmt="",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=100.0,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Pourcentage (%) dans sa population de référence"},
        xticklabels=col_labels,
        yticklabels=y_labels,
    )
    ax.set_xlabel("Composantes de multilabel_confusion_matrix ([[TN, FP], [FN, TP]])")
    ax.set_ylabel("Genre")
    ax.set_title(
        f"Matrices de Confusion Multi-Label en % (multilabel_confusion_matrix) — Top {k}{title_suffix}"
    )
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Matrice multilabel_confusion_matrix (%) sauvegardée sous : {output_path}")


def plot_mcm_2x2_grid(
    y_true_bin,
    y_pred_bin,
    all_genres,
    max_classes=12,
    title_suffix="",
    output_path="./results/mcm_2x2_grid_pct.png",
):
    """
    Affiche les vraies petites matrices 2x2 (`[[TN, FP], [FN, TP]]`) en % pour les genres principaux.
    """
    mcm = multilabel_confusion_matrix(y_true_bin, y_pred_bin)
    supports = y_true_bin.sum(axis=0)
    n_show = min(max_classes, len(all_genres))
    top_indices = np.argsort(supports)[::-1][:n_show]

    cols = 4
    rows = math.ceil(n_show / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.8 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for i, ax in enumerate(axes_flat):
        if i >= n_show:
            ax.axis("off")
            continue

        idx = top_indices[i]
        tn, fp, fn, tp = [int(v) for v in mcm[idx].ravel()]
        pos_tot = tp + fn
        neg_tot = tn + fp

        mat_2x2_pct = np.array(
            [
                [(tn / neg_tot * 100.0) if neg_tot else 0.0, (fp / neg_tot * 100.0) if neg_tot else 0.0],
                [(fn / pos_tot * 100.0) if pos_tot else 0.0, (tp / pos_tot * 100.0) if pos_tot else 0.0],
            ],
            dtype=np.float64,
        )
        labels_2x2 = np.array(
            [
                [f"TN {mat_2x2_pct[0, 0]:.1f}%\n({tn})", f"FP {mat_2x2_pct[0, 1]:.1f}%\n({fp})"],
                [f"FN {mat_2x2_pct[1, 0]:.1f}%\n({fn})", f"TP {mat_2x2_pct[1, 1]:.1f}%\n({tp})"],
            ]
        )

        sns.heatmap(
            mat_2x2_pct,
            annot=labels_2x2,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=100.0,
            cbar=False,
            linewidths=0.6,
            linecolor="white",
            xticklabels=["Préd 0", "Préd 1"],
            yticklabels=["Vrai 0", "Vrai 1"],
            ax=ax,
            annot_kws={"size": 8},
        )
        ax.set_title(f"{all_genres[idx]} (n={pos_tot})", fontsize=9.5, fontweight="bold")
        ax.tick_params(axis="both", labelsize=7.5)

    fig.suptitle(
        f"Matrices 2x2 par genre en % ([[TN, FP], [FN, TP]]){title_suffix}",
        fontsize=11,
    )
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Grille 2x2 multilabel_confusion_matrix sauvegardée sous : {output_path}")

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
    top_indices = np.argsort(supports)[::-1][:k][::-1]

    genres_lbl = [f"{all_genres[i]} (n={int(supports[i])})" for i in top_indices]
    _, _, f1_fix_all, _ = precision_recall_fscore_support(y_true_bin, y_pred_fixed, average=None, zero_division=0)
    prec_cal_all, rec_cal_all, f1_cal_all, _ = precision_recall_fscore_support(y_true_bin, y_pred_calib, average=None, zero_division=0)
    f1_fix_pct = [f1_fix_all[i] * 100.0 for i in top_indices]
    f1_cal_pct = [f1_cal_all[i] * 100.0 for i in top_indices]
    prec_cal_pct = [prec_cal_all[i] * 100.0 for i in top_indices]
    rec_cal_pct = [rec_cal_all[i] * 100.0 for i in top_indices]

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
    json_path="data/dataset_discogs_cleaned.json",
    model_path="./results/best_model.pth",
    thresholds_out_path="./results/best_thresholds.json",
    threshold=0.5,
    top_k=15,
    architecture="convnext-base",
):
    """Évalue un checkpoint sur validation (calibration) puis sur test.

    Étapes : chargement du modèle et de ses poids, calibration des seuils
    par genre sur la validation, prédictions test à seuil fixe et à seuils
    calibrés, courbe ROC/AUC, rapports de classification, tableau par genre,
    résumé global et figures dans ``./results/``. Si le checkpoint est
    absent, le script s'arrête proprement sans rien écrire.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du périphérique : {device}")

    print("Chargement des données de validation et de test...")
    _, val_ds, test_ds, all_genres = get_dataloaders(json_path=json_path, batch_size=32)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

    print(f"Nombre total de classes : {len(all_genres)}")

    model = get_model(architecture=architecture, num_classes=len(all_genres)).to(device)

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
    print("\n" + "=" * 80)
    print(f"CLASSIFICATION REPORT — SEUIL FIXE ({threshold:.2f})")
    print("=" * 80)
    print(classification_report(all_targets_ml, y_pred_fixed, target_names=all_genres, zero_division=0))

    print("\n" + "=" * 80)
    print("CLASSIFICATION REPORT — SEUILS CALIBRÉS PAR GENRE (VAL)")
    print("=" * 80)
    print(classification_report(all_targets_ml, y_pred_calib, target_names=all_genres, zero_division=0))

    # --- 5. Comparaison détaillée par genre ---
    print("\n" + "=" * 98)
    print(f"COMPARAISON PAR GENRE SUR LE TEST : SEUIL FIXE ({threshold:.2f}) vs SEUIL CALIBRÉ (VAL)")
    print("=" * 98)
    print(
        f"{'Genre':<20} | {'Supp':>4} | {'AUC':>5} | {'Seuil':>5} | "
        f"{'F1(0.5)':>7} | {'F1(cal)':>7} | {'Prec(cal)':>9} | {'Rec(cal)':>8}"
    )
    print("-" * 98)

    _, _, f1_fix_all, _ = precision_recall_fscore_support(all_targets_ml, y_pred_fixed, average=None, zero_division=0)
    prec_cal_all, rec_cal_all, f1_cal_all, _ = precision_recall_fscore_support(all_targets_ml, y_pred_calib, average=None, zero_division=0)
    for idx, genre in enumerate(all_genres):
        y_t = all_targets_ml[:, idx]
        auc_str = f"{per_genre_auc[idx]:>5.3f}" if not np.isnan(per_genre_auc[idx]) else "  N/A"
        f1_fix = f1_fix_all[idx]
        f1_cal = f1_cal_all[idx]
        prec_cal = prec_cal_all[idx]
        rec_cal = rec_cal_all[idx]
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
        _, _, f1_fix, _ = precision_recall_fscore_support(all_targets_ml, y_pred_fixed, average=avg, zero_division=0)
        p_cal, r_cal, f1_cal, _ = precision_recall_fscore_support(all_targets_ml, y_pred_calib, average=avg, zero_division=0)
        auc_val = auc_by_avg[avg]
        auc_str = f"{auc_val:>8.3f}" if not np.isnan(auc_val) else "     N/A"
        print(
            f"{avg:<10} | {f1_fix:>9.3f} | {f1_cal:>10.3f} | "
            f"{p_cal:>12.3f} | {r_cal:>11.3f} | {auc_str}"
        )

    # --- 7. Graphiques basés sur multilabel_confusion_matrix + barres calibrées ---
    plot_multilabel_mcm_pct(
        all_targets_ml,
        y_pred_fixed,
        all_genres,
        top_k=top_k,
        title_suffix=f" (seuil={threshold:.2f})",
        output_path="./results/mcm_multilabel_pct_fixed.png",
    )
    plot_multilabel_mcm_pct(
        all_targets_ml,
        y_pred_calib,
        all_genres,
        top_k=top_k,
        title_suffix=" (seuils calibrés)",
        output_path="./results/mcm_multilabel_pct_calibrated.png",
    )
    plot_mcm_2x2_grid(
        all_targets_ml,
        y_pred_fixed,
        all_genres,
        max_classes=12,
        title_suffix=f" (seuil={threshold:.2f})",
        output_path="./results/mcm_2x2_grid_fixed.png",
    )
    plot_mcm_2x2_grid(
        all_targets_ml,
        y_pred_calib,
        all_genres,
        max_classes=12,
        title_suffix=" (seuils calibrés)",
        output_path="./results/mcm_2x2_grid_calibrated.png",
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