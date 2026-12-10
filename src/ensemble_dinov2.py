"""EXP-CV-12 : ensemble DINOv2 EXP-CV-07 + EXP-CV-09 (moyenne de probabilites).

Aucun entrainement (voir CAHIER_DE_RECHERCHE.md, entree EXP-CV-12) :
probabilite ensemble = moyenne 0.5/0.5 des sigmoid des deux modeles,
seuils calibres sur la validation avec find_best_thresholds_per_class
(src/evaluate.py, protocole inchange), metriques test pour l'ensemble
et pour chaque membre seul, dans la meme session.

Sorties dans --out-dir : rapport texte, seuils JSON, probabilites NPZ.
"""

import argparse
import hashlib
import json
import os

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from dataset import get_dataloaders
from evaluate import find_best_thresholds_per_class
from models import get_model

MEMBERS = [
    (
        "EXP-CV-19 (bloc 12, dataset_ml)",
        "archives/2026_12_10_results_dinov2_phaseb_ml_v2/best_model_dinov2_phaseb.pth",
        "archives/2026_12_10_results_dinov2_phaseb_ml_v2/best_thresholds.json",
    ),
    (
        "EXP-CV-20 (4 blocs, dataset_ml)",
        "archives/2026_12_10_results_dinov2_4blocks_ml_v2/best_model_dinov2_4blocks.pth",
        "archives/2026_12_10_results_dinov2_4blocks_ml_v2/best_thresholds.json",
    ),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_probs(model_path, loader, num_classes, device):
    model = get_model(architecture="dinov2-base", num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    scores, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            scores.append(torch.sigmoid(logits.float()).cpu().numpy())
            targets.append(y.numpy())
    return np.vstack(scores), np.vstack(targets).astype(int)


def stats(scores, targets, thr):
    pred = (scores >= thr).astype(int)
    tp = int(((pred == 1) & (targets == 1)).sum())
    fp = int(((pred == 1) & (targets == 0)).sum())
    fn = int(((pred == 0) & (targets == 1)).sum())
    tn = int(((pred == 0) & (targets == 0)).sum())
    return (
        tp, fp, fn, tn,
        precision_score(targets, pred, average="micro", zero_division=0),
        recall_score(targets, pred, average="micro", zero_division=0),
        f1_score(targets, pred, average="micro", zero_division=0),
        precision_score(targets, pred, average="macro", zero_division=0),
        recall_score(targets, pred, average="macro", zero_division=0),
        f1_score(targets, pred, average="macro", zero_division=0),
    )


def fmt_stats(mode, r):
    return (
        f"{mode}: TP={r[0]} FP={r[1]} FN={r[2]} TN={r[3]} | "
        f"P_micro={r[4]:.3f} R_micro={r[5]:.3f} F1_micro={r[6]:.3f} | "
        f"P_macro={r[7]:.3f} R_macro={r[8]:.3f} F1_macro={r[9]:.3f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="archives/2026_12_10_results_dinov2_ensemble_ml_v2",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out(f"Utilisation du peripherique : {device}")
    _, val_ds, test_ds, genres = get_dataloaders(
        json_path="data/dataset_ml.json", batch_size=32
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)
    num_classes = len(genres)

    member_val, member_test, y_val, y_test = {}, {}, None, None
    for name, path, _thr_path in MEMBERS:
        out(f"=== {name} ===")
        out(f"modele: {path}")
        out(f"sha256: {sha256(path)}")
        val_scores, val_targets = get_probs(path, val_loader, num_classes, device)
        test_scores, targets = get_probs(path, test_loader, num_classes, device)
        member_val[name] = val_scores
        member_test[name] = test_scores
        if y_val is None:
            y_val, y_test = val_targets, targets
        else:
            assert np.array_equal(y_val, val_targets)
            assert np.array_equal(y_test, targets)

    ens_val = np.mean([member_val[n] for n, _, _ in MEMBERS], axis=0)
    ens_test = np.mean([member_test[n] for n, _, _ in MEMBERS], axis=0)

    ens_thr = find_best_thresholds_per_class(y_val, ens_val)

    out("=== ENSEMBLE (moyenne 0.5/0.5) ===")
    out("AUC test micro=%.3f macro=%.3f weighted=%.3f" % (
        roc_auc_score(y_test, ens_test, average="micro"),
        roc_auc_score(y_test, ens_test, average="macro"),
        roc_auc_score(y_test, ens_test, average="weighted"),
    ))
    for mode, t in [("fixe 0.50", 0.5), ("calibre", ens_thr[None, :])]:
        out(fmt_stats(mode, stats(ens_test, y_test, t)))
    out("F1 fixe  micro=%.3f macro=%.3f weighted=%.3f samples=%.3f" % (
        f1_score(y_test, (ens_test >= 0.5).astype(int), average="micro", zero_division=0),
        f1_score(y_test, (ens_test >= 0.5).astype(int), average="macro", zero_division=0),
        f1_score(y_test, (ens_test >= 0.5).astype(int), average="weighted", zero_division=0),
        f1_score(y_test, (ens_test >= 0.5).astype(int), average="samples", zero_division=0),
    ))
    ens_pred_cal = (ens_test >= ens_thr[None, :]).astype(int)
    out("F1 calibre micro=%.3f macro=%.3f weighted=%.3f samples=%.3f" % (
        f1_score(y_test, ens_pred_cal, average="micro", zero_division=0),
        f1_score(y_test, ens_pred_cal, average="macro", zero_division=0),
        f1_score(y_test, ens_pred_cal, average="weighted", zero_division=0),
        f1_score(y_test, ens_pred_cal, average="samples", zero_division=0),
    ))

    out("")
    out("=== MEMBRES SEULS (meme session) ===")
    for name, _, thr_path in MEMBERS:
        scores = member_test[name]
        out(f"--- {name} ---")
        out("AUC test micro=%.3f macro=%.3f weighted=%.3f" % (
            roc_auc_score(y_test, scores, average="micro"),
            roc_auc_score(y_test, scores, average="macro"),
            roc_auc_score(y_test, scores, average="weighted"),
        ))
        thr_dict = json.load(open(thr_path, encoding="utf-8"))
        thr = np.array([thr_dict[g] for g in genres])
        for mode, t in [("fixe 0.50", 0.5), ("calibre", thr[None, :])]:
            out(fmt_stats(mode, stats(scores, y_test, t)))

    out("")
    out("=== AUC PAR GENRE (ensemble) ===")
    for c, g in enumerate(genres):
        if y_test[:, c].sum() > 0:
            out(f"{g}: AUC={roc_auc_score(y_test[:, c], ens_test[:, c]):.3f} seuil={ens_thr[c]:.2f} support={int(y_test[:, c].sum())}")

    thr_path_out = os.path.join(args.out_dir, "best_thresholds_ensemble.json")
    with open(thr_path_out, "w", encoding="utf-8") as f:
        json.dump({g: float(ens_thr[i]) for i, g in enumerate(genres)}, f, indent=2, ensure_ascii=False)
    out(f"Seuils ensemble sauvegardes sous : {thr_path_out}")

    np.savez_compressed(
        os.path.join(args.out_dir, "probs_ensemble.npz"),
        val_probs=ens_val.astype(np.float32),
        val_targets=y_val,
        test_probs=ens_test.astype(np.float32),
        test_targets=y_test,
        thresholds=ens_thr.astype(np.float64),
        genres=np.array(genres),
    )
    with open(os.path.join(args.out_dir, "ensemble_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
