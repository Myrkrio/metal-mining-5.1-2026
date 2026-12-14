"""
Projection UMAP 2D et 3D des embeddings du split de test.

Script autonome, non importé par le reste du projet (sauf usage manuel
depuis la racine) : `plot_umap_2d_and_3d` charge un checkpoint (par défaut
le modèle ConvNeXt courant et ``data/dataset_ml.json``), extrait les
embeddings normalisés L2 du test, les projette en 2D et 3D et sauvegarde
les figures PNG (+ HTML interactif 3D si plotly est disponible). Pour
l'affichage, chaque pochette multi-label reçoit un genre unique : le plus
fréquent parmi ses genres actifs présents dans le top-k (voir
`_assign_display_labels`) ; les centroïdes des genres affichés sont tracés
en losanges. Les paramètres UMAP par défaut (neighbors=15, min_dist=0,05,
metric="cosine", seed 42) correspondent à ceux utilisés pour les figures
archivées des expériences.
"""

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
    """Assigne un label d'affichage unique pour la carte tout en comptant les supports réels."""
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


def _render_umap_2d(
    coords_2d,
    plotted_labels,
    top_indices,
    total_per_genre,
    all_genres,
    output_path,
    n_neighbors,
    min_dist,
):
    """Trace et sauvegarde la projection UMAP 2D avec centroïdes."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.figure(figsize=(13, 8))

    other_mask = plotted_labels == "Autres / Aucun"
    if other_mask.any():
        plt.scatter(
            coords_2d[other_mask, 0],
            coords_2d[other_mask, 1],
            c="#d3d3d3",
            s=12,
            alpha=0.22,
            label=f"Autres / Aucun ({int(other_mask.sum())})",
        )

    cmap = plt.get_cmap("tab10")
    for rank, idx in enumerate(top_indices):
        genre = all_genres[idx]
        mask = plotted_labels == genre
        color = cmap(rank % 10)
        plt.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            color=color,
            s=20,
            alpha=0.75,
            label=f"{genre} (plotted={int(mask.sum())}, total={int(total_per_genre[idx])})",
        )
        if mask.any():
            centroid = coords_2d[mask].mean(axis=0)
            plt.scatter(
                [centroid[0]],
                [centroid[1]],
                color=color,
                edgecolor="black",
                linewidth=1.0,
                marker="D",
                s=65,
                zorder=5,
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


def _render_umap_3d(
    coords_3d,
    plotted_labels,
    top_indices,
    total_per_genre,
    all_genres,
    targets_ml,
    output_png,
    output_html,
    n_neighbors,
    min_dist,
):
    """Trace une vue 3D statique (2 angles) et, si plotly est installé, un export HTML interactif."""
    os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
    cmap = plt.get_cmap("tab10")
    viewpoints = [(22, 35), (22, 125)]

    fig = plt.figure(figsize=(18, 8.5))
    for v_idx, (elev, azim) in enumerate(viewpoints):
        ax = fig.add_subplot(1, 2, v_idx + 1, projection="3d")

        other_mask = plotted_labels == "Autres / Aucun"
        if other_mask.any():
            ax.scatter(
                coords_3d[other_mask, 0],
                coords_3d[other_mask, 1],
                coords_3d[other_mask, 2],
                c="#d3d3d3",
                s=9,
                alpha=0.18,
                label=f"Autres / Aucun ({int(other_mask.sum())})" if v_idx == 0 else None,
            )

        for rank, idx in enumerate(top_indices):
            genre = all_genres[idx]
            mask = plotted_labels == genre
            color = cmap(rank % 10)
            ax.scatter(
                coords_3d[mask, 0],
                coords_3d[mask, 1],
                coords_3d[mask, 2],
                color=color,
                s=16,
                alpha=0.75,
                label=(
                    f"{genre} (plotted={int(mask.sum())}, total={int(total_per_genre[idx])})"
                    if v_idx == 0
                    else None
                ),
            )
            if mask.any():
                centroid = coords_3d[mask].mean(axis=0)
                ax.scatter(
                    [centroid[0]],
                    [centroid[1]],
                    [centroid[2]],
                    color=color,
                    edgecolor="black",
                    linewidth=0.9,
                    marker="D",
                    s=55,
                )

        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_zlabel("UMAP 3")
        ax.set_title(f"Vue {v_idx + 1} (elev={elev}°, azim={azim}°)")
        ax.view_init(elev=elev, azim=azim)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        bbox_to_anchor=(1.01, 0.96),
        loc="upper left",
        borderaxespad=0.0,
        fontsize=8.5,
    )
    fig.suptitle(
        f"UMAP 3D des embeddings (convnext-base, neighbors={n_neighbors}, min_dist={min_dist})",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 0.86, 0.95])
    plt.savefig(output_png, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Carte UMAP 3D (PNG) sauvegardée sous : {output_png}")

    # Export interactif optionnel si plotly est disponible
    try:
        import plotly.graph_objects as go

        hover_texts = []
        for row in targets_ml:
            active_genres = [all_genres[i] for i in np.where(row == 1.0)[0]]
            hover_texts.append(", ".join(active_genres) if active_genres else "Aucun")

        plotly_palette = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
            "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
        ]
        traces = []

        other_mask = plotted_labels == "Autres / Aucun"
        if other_mask.any():
            traces.append(
                go.Scatter3d(
                    x=coords_3d[other_mask, 0],
                    y=coords_3d[other_mask, 1],
                    z=coords_3d[other_mask, 2],
                    mode="markers",
                    name=f"Autres / Aucun ({int(other_mask.sum())})",
                    marker=dict(size=2.5, color="#bdbdbd", opacity=0.20),
                    text=[hover_texts[i] for i in np.where(other_mask)[0]],
                    hovertemplate="<b>%{text}</b><br>(%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>",
                )
            )

        for rank, idx in enumerate(top_indices):
            genre = all_genres[idx]
            mask = plotted_labels == genre
            color = plotly_palette[rank % len(plotly_palette)]
            # Masque les classes au-delà du Top 8 au démarrage pour garder la 3D lisible
            vis = True if rank < 8 else "legendonly"

            traces.append(
                go.Scatter3d(
                    x=coords_3d[mask, 0],
                    y=coords_3d[mask, 1],
                    z=coords_3d[mask, 2],
                    mode="markers",
                    name=f"{genre} ({int(mask.sum())}/{int(total_per_genre[idx])})",
                    visible=vis,
                    marker=dict(size=4.0, color=color, opacity=0.80),
                    text=[hover_texts[i] for i in np.where(mask)[0]],
                    hovertemplate="<b>%{text}</b><br>(%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>",
                )
            )

            if mask.any():
                centroid = coords_3d[mask].mean(axis=0)
                traces.append(
                    go.Scatter3d(
                        x=[centroid[0]],
                        y=[centroid[1]],
                        z=[centroid[2]],
                        mode="markers",
                        name=f"Centroïde {genre}",
                        visible=vis,
                        showlegend=False,
                        marker=dict(
                            size=8.5,
                            symbol="diamond",
                            color=color,
                            line=dict(color="black", width=1.5),
                        ),
                        text=[f"Centroïde {genre}"],
                        hovertemplate="<b>%{text}</b><br>(%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>",
                    )
                )

        layout = go.Layout(
            title=f"UMAP 3D interactif — tout le jeu de test (neighbors={n_neighbors}, min_dist={min_dist})",
            margin=dict(l=0, r=0, b=0, t=40),
            scene=dict(
                xaxis_title="UMAP 1",
                yaxis_title="UMAP 2",
                zaxis_title="UMAP 3",
            ),
        )
        os.makedirs(os.path.dirname(output_html) or ".", exist_ok=True)
        go.Figure(data=traces, layout=layout).write_html(output_html)
        print(f"Carte UMAP 3D interactive (HTML) sauvegardée sous : {output_html}")
    except ImportError:
        print("Info : 'plotly' n'est pas installé, export HTML ignoré (pip install plotly pour l'activer).")


def plot_umap_2d_and_3d(
    json_path="data/dataset_ml.json",
    model_path="./results/best_model.pth",
    output_2d_path="./results/umap_embeddings_2d.png",
    output_3d_png_path="./results/umap_embeddings_3d.png",
    output_3d_html_path="./results/umap_embeddings_3d.html",
    batch_size=32,
    top_k=15,
    n_neighbors=15,
    min_dist=0.05,
    metric="cosine",
    random_state=42,
    architecture="convnext-base",
):
    """Calcule les projections UMAP 2D et 3D des embeddings et sauvegarde les visualisations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du périphérique : {device}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint introuvable : {model_path}")

    _, _, test_ds, all_genres = get_dataloaders(json_path=json_path, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = get_model(architecture=architecture, num_classes=len(all_genres)).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)

    print("Extraction des embeddings...")
    embeddings, targets_ml = extract_embeddings_and_targets(model, test_loader, device)
    plotted_labels, top_indices, total_per_genre = _assign_display_labels(
        targets_ml, all_genres, top_k=top_k
    )

    print(f"Projection UMAP 2D (n_neighbors={n_neighbors}, min_dist={min_dist}, metric={metric})...")
    coords_2d = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
        compatibility_layout=True,
    ).fit_transform(embeddings)
    _render_umap_2d(
        coords_2d=coords_2d,
        plotted_labels=plotted_labels,
        top_indices=top_indices,
        total_per_genre=total_per_genre,
        all_genres=all_genres,
        output_path=output_2d_path,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
    )

    print(f"Projection UMAP 3D (n_neighbors={n_neighbors}, min_dist={min_dist}, metric={metric})...")
    coords_3d = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
        compatibility_layout=True,
    ).fit_transform(embeddings)
    _render_umap_3d(
        coords_3d=coords_3d,
        plotted_labels=plotted_labels,
        top_indices=top_indices,
        total_per_genre=total_per_genre,
        all_genres=all_genres,
        targets_ml=targets_ml,
        output_png=output_3d_png_path,
        output_html=output_3d_html_path,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
    )

    return coords_2d, coords_3d


if __name__ == "__main__":
    plot_umap_2d_and_3d()