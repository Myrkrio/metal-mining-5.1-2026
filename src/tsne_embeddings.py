"""
Projection t-SNE (2D affichée, 3 composantes calculées) des embeddings du test.

Script autonome, non importé par le reste du projet : il charge le modèle
courant (ConvNeXt-Base, ``./results/best_model.pth``, ``data/dataset_ml.json``),
extrait les embeddings du split de test via `extract_features`, puis trace
une carte 2D où chaque point est coloré par son premier genre actif
(``argmax`` de la cible) parmi les 10 genres les plus fréquents du sous-ensemble
affiché ; les autres points sont en gris. La sortie est sauvegardée dans
``./results/tsne_covers.png``. La perplexité est adaptée à la taille du
sous-échantillon effectivement projeté.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

from dataset import get_dataloaders
from models import get_model


def extract_features(model, loader, device, max_samples=2500):
    """Embeddings et cibles du loader, tronqués à ``max_samples`` si demandé.

    L'extraction s'arrête dès que le quota est atteint (le dernier batch peut
    dépasser légèrement le quota, puis les tableaux sont tronqués proprement).
    """
    model.eval()
    embeddings_list = []
    targets_list = []
    seen = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                emb = model.extract_embeddings(images)
            embeddings_list.append(emb.float().cpu().numpy())
            targets_list.append(targets.numpy())

            seen += images.size(0)
            if max_samples and seen >= max_samples:
                break

    embeddings = np.vstack(embeddings_list)
    targets = np.vstack(targets_list)
    if max_samples:
        embeddings = embeddings[:max_samples]
        targets = targets[:max_samples]
    return embeddings, targets


def main():
    """Point d'entrée : extraction des embeddings du test puis carte t-SNE 2D."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    architecture = "convnext-base"
    batch_size = 32
    top_k_legend = 10

    _, _, test_ds, all_genres = get_dataloaders(
        json_path="data/dataset_ml.json", batch_size=batch_size
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = get_model(
        architecture=architecture,
        num_classes=len(all_genres),
        dropout=0.3,
    ).to(device)
    model.load_state_dict(torch.load("./results/best_model.pth", map_location=device))

    embeddings, targets = extract_features(model, test_loader, device, max_samples=10000)
    print(f"Embeddings extraits : {embeddings.shape}")

    n_samples = len(embeddings)
    perplexity = min(30, max(5, (n_samples - 1) // 3))

    tsne = TSNE(
        n_components=3,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=42,
    )
    coords_2d = tsne.fit_transform(embeddings)

    has_any_label = targets.sum(axis=1) > 0
    genre_indices = np.argmax(targets, axis=1)

    counts_in_subset = targets.sum(axis=0)
    ranked_indices = np.argsort(counts_in_subset)[::-1]
    shown_indices = [i for i in ranked_indices[:top_k_legend] if counts_in_subset[i] > 0]
    shown_set = set(shown_indices)

    plt.figure(figsize=(11, 8))

    # Points sans label ou hors top_k en gris clair
    other_mask = (~has_any_label) | (
        has_any_label & ~np.isin(genre_indices, list(shown_set))
    )
    if np.any(other_mask):
        plt.scatter(
            coords_2d[other_mask, 0],
            coords_2d[other_mask, 1],
            c="lightgray",
            s=10,
            alpha=0.35,
            label=f"Autres / Aucun ({int(other_mask.sum())})",
        )

    for idx in shown_indices:
        mask = has_any_label & (genre_indices == idx)
        if np.any(mask):
            plt.scatter(
                coords_2d[mask, 0],
                coords_2d[mask, 1],
                s=15,
                alpha=0.75,
                label=f"{all_genres[idx]} (plotted={int(mask.sum())}, total={int(counts_in_subset[idx])})",
            )

    plt.title(f"t-SNE des embeddings ({architecture}, perp={perplexity})")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize="small")
    plt.tight_layout()
    plt.savefig("./results/tsne_covers.png", dpi=200)
    plt.show()
    print("Graphique sauvegarde dans ./results/tsne_covers.png")


if __name__ == "__main__":
    main()