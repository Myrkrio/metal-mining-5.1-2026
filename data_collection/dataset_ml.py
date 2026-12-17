"""
Construction de ``data/dataset_ml.json`` à partir des pochettes téléchargées.

Entrées :
- ``./data/covers/`` : images ``.jpg`` nommées ``<Artiste> - <Album>.jpg``
  (convention produite par ``enrich_covers.py``) ;
- ``./data/bands_genres_cleaned.json`` : dictionnaire artiste -> genres
  (``bands_genres.json`` nettoyé par ``scripts/clean_genres.py``).

Sortie : ``./data/dataset_ml.json``, une entrée par pochette retrouvée
(``band``, ``album``, ``cover_path``, ``genres``). Les genres très rares sont
ensuite fusionnés ou supprimés par `merge_rare_genres`
(``utils/genres_processing.py``, seuils par défaut ``min_samples=45`` et
``min_ratio=0,004``) : ce sont ces seuils qui définissent le nombre de genres
retenus dans les expériences (par exemple 23 genres pour l'ancien dataset,
25 après l'enrichissement du scraping).

Lancement depuis la racine du dépôt : ``python data_collection/dataset_ml.py``.
"""

import os
import json
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.genres_processing import merge_rare_genres


def generate_ml_dataset_from_covers(
    covers_dir="./data/covers",
    genres_json_path="./data/bands_genres_cleaned.json",
    output_json_path="./data/dataset_ml.json"
):
    """Génère le dataset ML en associant chaque pochette à son artiste.

    Ne retourne rien : le JSON final est écrit dans ``output_json_path`` et
    un bilan (fichiers analysés, conservés, ignorés, supprimés comme rares)
    est affiché sur la console.
    """
    if not os.path.exists(genres_json_path):
        print(f"Erreur : Fichier des genres introuvable : {genres_json_path}")
        return

    if not os.path.exists(covers_dir):
        print(f"Erreur : Dossier des covers introuvable : {covers_dir}")
        return

    print(f"Chargement des genres depuis {genres_json_path}...")
    with open(genres_json_path, "r", encoding="utf-8") as f:
        bands_genres = json.load(f)
        # Index par nom de fichier Windows : les caractères interdits dans un
        # nom de fichier (<>:"/\|?*) sont remplacés par "_" des deux côtés
        # (dictionnaire et nom de fichier) pour que la correspondance tienne.
        normalized_genres = {
            re.sub(r'[<>:"/\\|?*]', "_", band): (band, genres)
            for band, genres in bands_genres.items()
        }

    ml_dataset = []
    skipped_covers = 0
    files = [f for f in os.listdir(covers_dir) if f.lower().endswith(".jpg")]

    print(f"Analyse de {len(files)} fichiers dans {covers_dir}...")

    for filename in files:
        name_without_ext = os.path.splitext(filename)[0]
        artist_name, album_name, genres = None, "Unknown", None

        # Le nom de fichier est de la forme "<Artiste> - <Album>" ; l'artiste
        # peut lui-même contenir " - ", donc on essaie les préfixes croissants
        # et on garde le premier qui existe dans le dictionnaire des genres.
        if " - " in name_without_ext:
            tokens = name_without_ext.split(" - ")
            for i in range(1, len(tokens)):
                candidate = " - ".join(tokens[:i]).strip()
                if candidate in normalized_genres:
                    artist_name, genres = normalized_genres[candidate]
                    album_name = " - ".join(tokens[i:]).strip()
                    break
        elif name_without_ext in normalized_genres:
            artist_name, genres = normalized_genres[name_without_ext]

        if not genres:
            skipped_covers += 1
            continue

        cover_path = os.path.join(covers_dir, filename)

        ml_dataset.append({
            "band": artist_name,
            "album": album_name,
            "cover_path": cover_path,
            "genres": genres
        })

    # Fusions/suppressions des genres trop rares (seuils de l'expérience
    # historique : au moins 45 pochettes et 0,4 % du dataset pour subsister).
    before_merge_count = len(ml_dataset)
    ml_dataset, merge_report = merge_rare_genres(ml_dataset, min_samples=45, min_ratio=0.004)
    removed_after_merge = merge_report["dropped_covers"]

    print(f"\nFusions / suppressions des genres rares (seuil = {merge_report['threshold']} covers) :")
    for src, dst in merge_report["mapping"].items():
        print(f"  {src:<15} -> {dst if dst else 'SUPPRIMÉ'}")


    parent = os.path.dirname(output_json_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(ml_dataset, f, indent=4, ensure_ascii=False)

    print(f"\nDataset ML généré avec succès : {output_json_path}")
    print(f"  Total covers analysées : {len(files)}")
    print(f"  Covers conservées      : {len(ml_dataset)}")
    print(f"  Covers ignorées (null) : {skipped_covers}")
    print(f"  Covers supprimées (rare) : {removed_after_merge}")
    print(f"  Covers finales retenues  : {len(ml_dataset)}")



if __name__ == "__main__":
    generate_ml_dataset_from_covers()