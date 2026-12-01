import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import umap

from dataset import get_dataloaders
from models import get_model


def extract_embeddings_and_targets(model, loader, device):
    """Extrait les embeddings (normalisés L2) et les cibles multi-labels."""
    model.eval()
    embeddings_list = []
    targets_list = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                if hasattr(model, "extract_embeddings"):
                    feats = model.extract_embeddings(images)
                else:
                    # Repli générique si extract_embeddings n'est pas exposé
                    feats = model.forward_features(images)
                    if feats.ndim > 2:
                        feats = feats.mean(dim=(-2, -1))

            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=1)
            embeddings_list.append(feats.cpu().numpy())
            targets_list.append(targets.numpy())

    return np.vstack(embeddings_list), np.vstack(targets_list)


def _assign_display_labels(targets_ml, all_genres, top_k=10):
    """Assigne un label d'affichage unique pour la carte 2D tout en comptant les supports réels."""
    total_per_genre = targets_ml.sum(axis=0).astype(int)
    top_indices = np.argsort(total_per_genre)[::-1][:top_k]
    top_set = set(int(i) for i in top_indices)

    plotted_labels = []
    for row in targets_ml:
        active = np.where(row == 1.0)[0]
        top_active = [int(i) for i in active if int(i) in top_set]
        if top_active:
            # Parmi les genres actifs dans le top_k, on choisit le plus fréquent (puis l'ordre d'index)
            chosen = max(top_active, key=lambda idx: (total_per_genre[idx], -idx))
            plotted_labels.append(all_genres[chosen])
        else:
            plotted_labels.append("Autres / Aucun")

    return np.array(plotted_labels), top_indices, total_per_genre


def plot_umap_2d(
    json_path="data/dataset_ml.json",
    model_path="./results/best_model.pth",
    output_path="./results/umap_embeddings_2d.png",
    batch_size=32,
    top_k=10,
    n_neighbors=30,
    min_dist=0.2,
    metric="cosine",
    random_state=42,
):
    """Calcule une projection UMAP 2D des embeddings et sauvegarde le graphique."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du périphérique : {device}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint introuvable : {model_path}")

    _, _, test_ds, all_genres = get_dataloaders(json_path=json_path, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = get_model(architecture="convnext-base", num_classes=len(all_genres)).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)

    print("Extraction des embeddings...")
    embeddings, targets_ml = extract_embeddings_and_targets(model, test_loader, device)

    print(f"Projection UMAP 2D (n_neighbors={n_neighbors}, min_dist={min_dist}, metric={metric})...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
    )
    coords_2d = reducer.fit_transform(embeddings)

    plotted_labels, top_indices, total_per_genre = _assign_display_labels(
        targets_ml, all_genres, top_k=top_k
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.figure(figsize=(13, 8))

    # Trace d'abord "Autres / Aucun" en arrière-plan
    other_mask = plotted_labels == "Autres / Aucun"
    if other_mask.any():
        plt.scatter(
            coords_2d[other_mask, 0],
            coords_2d[other_mask, 1],
            c="#d3d3d3",
            s=14,
            alpha=0.35,
            label=f"Autres / Aucun ({int(other_mask.sum())})",
        )

    cmap = plt.get_cmap("tab10")
    for rank, idx in enumerate(top_indices):
        genre = all_genres[idx]
        mask = plotted_labels == genre
        plotted_count = int(mask.sum())
        total_count = int(total_per_genre[idx])
        plt.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            color=cmap(rank % 10),
            s=22,
            alpha=0.80,
            label=f"{genre} (plotted={plotted_count}, total={total_count})",
        )

    plt.title(f"UMAP 2D des embeddings (convnext-base, neighbors={n_neighbors}, min_dist={min_dist})")
    plt.xlabel("UMAP Dimension 1")
    plt.ylabel("UMAP Dimension 2")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0, fontsize=8.5)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Carte UMAP 2D sauvegardée sous : {output_path}")
    return coords_2d


if __name__ == "__main__":
    plot_umap_2d()