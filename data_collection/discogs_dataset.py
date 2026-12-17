import json
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.genres_processing import clean_genre_string, merge_rare_genres


def generate_discogs_dataset_from_covers(
    covers_dir: str = "./data/covers",
    discogs_raw_path: str = "./data/discogs_raw.json",
    output_json_path: str = "./data/dataset_discogs_cleaned.json",
) -> None:
    if not os.path.exists(discogs_raw_path):
        print(f"Erreur : Fichier Discogs introuvable : {discogs_raw_path}")
        return

    if not os.path.exists(covers_dir):
        print(f"Erreur : Dossier des covers introuvable : {covers_dir}")
        return

    print(f"Chargement des données Discogs depuis {discogs_raw_path}...")
    with open(discogs_raw_path, "r", encoding="utf-8") as f:
        discogs_raw = json.load(f)

    normalized_discogs = {}
    for raw_key, entry in discogs_raw.items():
        if "|||" not in raw_key:
            continue
        band, album = raw_key.split("|||", 1)
        norm_band = re.sub(r'[<>:"/\\|?*]', "_", band)
        norm_album = re.sub(r'[<>:"/\\|?*]', "_", album)
        normalized_discogs[(norm_band, norm_album)] = (band, album, entry)

    discogs_dataset = []
    not_in_discogs = 0
    empty_or_non_metal = 0
    files = [f for f in os.listdir(covers_dir) if f.lower().endswith(".jpg")]

    print(f"Analyse de {len(files)} fichiers dans {covers_dir}...")

    for filename in files:
        name_without_ext = os.path.splitext(filename)[0]
        if " - " not in name_without_ext:
            not_in_discogs += 1
            continue

        matched = None
        tokens = name_without_ext.split(" - ")
        for i in range(1, len(tokens)):
            cand_band = " - ".join(tokens[:i]).strip()
            cand_album = " - ".join(tokens[i:]).strip()
            if (cand_band, cand_album) in normalized_discogs:
                matched = normalized_discogs[(cand_band, cand_album)]
                break

        if matched is None:
            not_in_discogs += 1
            continue

        band_name, album_name, entry = matched
        if entry is None:
            empty_or_non_metal += 1
            continue

        raw_styles = entry.get("styles") or []
        cleaned_genres = clean_genre_string(", ".join(raw_styles))
        if not cleaned_genres:
            empty_or_non_metal += 1
            continue

        discogs_dataset.append(
            {
                "band": band_name,
                "album": album_name,
                "cover_path": os.path.join(covers_dir, filename),
                "genres": cleaned_genres,
            }
        )

    discogs_dataset, merge_report = merge_rare_genres(
        discogs_dataset, min_samples=45, min_ratio=0.004
    )

    print(
        f"\nFusions / suppressions des genres rares (seuil = {merge_report['threshold']} covers) :"
    )
    for src, dst in merge_report["mapping"].items():
        print(f"  {src:<15} -> {dst if dst else 'SUPPRIMÉ'}")

    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(discogs_dataset, f, indent=4, ensure_ascii=False)

    print(f"\nDataset Discogs généré avec succès : {output_json_path}")
    print(f"  Total covers analysées         : {len(files)}")
    print(f"  Absentes de discogs_raw.json   : {not_in_discogs}")
    print(f"  Sans style Metal valide        : {empty_or_non_metal}")
    print(f"  Covers supprimées (rare)       : {merge_report['dropped_covers']}")
    print(f"  Covers finales retenues        : {len(discogs_dataset)}")


if __name__ == "__main__":
    generate_discogs_dataset_from_covers()
