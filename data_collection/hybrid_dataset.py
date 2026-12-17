import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_collection.dataset_ml import generate_ml_dataset_from_covers
from data_collection.discogs_dataset import generate_discogs_dataset_from_covers
from utils.genres_processing import clean_genres_file, merge_rare_genres


def ensure_source_datasets(
    covers_dir: str,
    bands_raw_path: str,
    bands_cleaned_path: str,
    dataset_ml_path: str,
    discogs_raw_path: str,
    dataset_discogs_path: str,
) -> None:
    """Génère automatiquement les datasets intermédiaires manquants à partir des fichiers bruts."""
    if not os.path.exists(dataset_ml_path):
        print(f"[Auto-génération] {dataset_ml_path} absent.")
        if not os.path.exists(bands_cleaned_path):
            if not os.path.exists(bands_raw_path):
                raise FileNotFoundError(f"Fichier brut Metal Archives introuvable : {bands_raw_path}")
            print(f"[Auto-génération] Nettoyage de {bands_raw_path} -> {bands_cleaned_path}...")
            clean_genres_file(bands_raw_path, bands_cleaned_path)
        generate_ml_dataset_from_covers(
            covers_dir=covers_dir,
            genres_json_path=bands_cleaned_path,
            output_json_path=dataset_ml_path,
        )

    if not os.path.exists(dataset_discogs_path):
        print(f"[Auto-génération] {dataset_discogs_path} absent.")
        if not os.path.exists(discogs_raw_path):
            raise FileNotFoundError(f"Fichier brut Discogs introuvable : {discogs_raw_path}")
        generate_discogs_dataset_from_covers(
            covers_dir=covers_dir,
            discogs_raw_path=discogs_raw_path,
            output_json_path=dataset_discogs_path,
        )


def generate_hybrid_dataset(
    covers_dir: str = "./data/covers",
    bands_raw_path: str = "./data/bands_genres.json",
    bands_cleaned_path: str = "./data/bands_genres_cleaned.json",
    dataset_ml_path: str = "./data/dataset_ml.json",
    discogs_raw_path: str = "./data/discogs_raw.json",
    dataset_discogs_path: str = "./data/dataset_discogs_cleaned.json",
    output_json_path: str = "./data/dataset_hybrid.json",
    min_samples: int = 45,
    min_ratio: float = 0.004,
) -> List[Dict[str, Any]]:
    if not os.path.exists(covers_dir):
        raise FileNotFoundError(f"Dossier des covers introuvable : {covers_dir}")

    ensure_source_datasets(
        covers_dir=covers_dir,
        bands_raw_path=bands_raw_path,
        bands_cleaned_path=bands_cleaned_path,
        dataset_ml_path=dataset_ml_path,
        discogs_raw_path=discogs_raw_path,
        dataset_discogs_path=dataset_discogs_path,
    )

    with open(dataset_discogs_path, "r", encoding="utf-8") as f:
        discogs_data = json.load(f)

    with open(dataset_ml_path, "r", encoding="utf-8") as f:
        ma_data = json.load(f)

    # Indexation par nom de fichier de cover pour une jointure exacte
    discogs_by_file = {
        os.path.basename(item["cover_path"]): item for item in discogs_data if item.get("cover_path")
    }
    ma_by_file = {
        os.path.basename(item["cover_path"]): item for item in ma_data if item.get("cover_path")
    }

    cover_files = sorted(f for f in os.listdir(covers_dir) if f.lower().endswith(".jpg"))
    raw_hybrid: List[Dict[str, Any]] = []
    ignored_no_source = 0

    for filename in cover_files:
        if filename in discogs_by_file:
            src_item = discogs_by_file[filename]
            source = "discogs"
        elif filename in ma_by_file:
            src_item = ma_by_file[filename]
            source = "metal_archives"
        else:
            ignored_no_source += 1
            continue

        raw_hybrid.append(
            {
                "band": src_item["band"],
                "album": src_item["album"],
                "cover_path": os.path.join(covers_dir, filename),
                "genres": list(src_item["genres"]),
                "genre_source": source,
            }
        )

    # Filet de sécurité : fusion/suppression des classes devenues ultra-rares après priorité Discogs
    hybrid_dataset, merge_report = merge_rare_genres(
        raw_hybrid, min_samples=min_samples, min_ratio=min_ratio
    )

    source_counts = Counter(item["genre_source"] for item in hybrid_dataset)
    final_genres = sorted({g for item in hybrid_dataset for g in item["genres"]})

    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(hybrid_dataset, f, indent=4, ensure_ascii=False)

    print("=== BILAN DE GÉNÉRATION DU DATASET HYBRIDE ===")
    print(f"Fichier généré                       : {output_json_path}")
    print(f"Total images analysées (data/covers) : {len(cover_files)}")
    print(f"Covers ignorées (absentes des 2)     : {ignored_no_source}")
    print(f"Covers supprimées (genres rares)     : {merge_report['dropped_covers']}")
    print(f"Covers finales retenues              : {len(hybrid_dataset)}")
    if hybrid_dataset:
        print(
            f"  - Source Discogs (par album)       : {source_counts['discogs']} "
            f"({source_counts['discogs'] / len(hybrid_dataset):.1%})"
        )
        print(
            f"  - Fallback Metal Archives (groupe) : {source_counts['metal_archives']} "
            f"({source_counts['metal_archives'] / len(hybrid_dataset):.1%})"
        )
    else:
        print("Répartition des sources indisponible : le dataset hybride est vide.")

    print(f"\n=== TRAITEMENT DES GENRES RARES (seuil = {merge_report['threshold']} covers) ===")
    if not merge_report["mapping"]:
        print("  Aucun genre sous le seuil : toutes les classes sont conservées.")
    else:
        for src_genre, targets in merge_report["mapping"].items():
            action = f"fusionné -> {targets}" if targets else "SUPPRIMÉ (aucune co-occurrence)"
            print(f"  - {src_genre:<15} : {action}")

    print(f"\nGenres finaux conservés ({len(final_genres)}) : {final_genres}")
    return hybrid_dataset


if __name__ == "__main__":
    generate_hybrid_dataset()
