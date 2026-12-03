import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.genres_processing import clean_genre_string

DISCOGS_PATH = PROJECT_ROOT / "data" / "discogs_raw.json"
DATASET_ML_PATH = PROJECT_ROOT / "data" / "dataset_ml.json"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    discogs = load_json(DISCOGS_PATH)
    dataset_ml = load_json(DATASET_ML_PATH)

    # Genres de référence (les 22 genres finaux présents dans dataset_ml.json)
    valid_target_genres = {g for item in dataset_ml for g in item.get("genres", [])}

    total = len(dataset_ml)
    found_on_discogs = 0
    empty_raw_styles = 0
    valid_after_cleaning = 0
    only_heavy_discogs = 0

    raw_styles_counter = Counter()
    rejected_styles_counter = Counter()
    cleaned_discogs_counter = Counter()

    overlap_count = 0
    exact_match_count = 0
    jaccard_scores = []

    # Suivi par groupe pour repérer les variations inter-albums sur Discogs
    band_discogs_sets: dict[str, list[tuple[str, list[str], list[str]]]] = {}

    for item in dataset_ml:
        band = item["band"]
        album = item["album"]
        ma_genres = set(item.get("genres", []))

        d_entry = discogs.get(f"{band}|||{album}")
        if d_entry is None:
            continue

        found_on_discogs += 1
        raw_styles = d_entry.get("styles") or []
        if not raw_styles:
            empty_raw_styles += 1
            continue

        raw_styles_counter.update(raw_styles)

        # Passage dans le pipeline existant de nettoyage
        cleaned_raw = clean_genre_string(", ".join(raw_styles))
        # On ne garde que les genres appartenant aux 22 classes cibles
        cleaned_target = [g for g in cleaned_raw if g in valid_target_genres]

        for s in raw_styles:
            if not clean_genre_string(s):
                rejected_styles_counter[s] += 1

        if not cleaned_target:
            continue

        valid_after_cleaning += 1
        d_set = set(cleaned_target)
        cleaned_discogs_counter.update(d_set)

        if d_set == {"Heavy"}:
            only_heavy_discogs += 1

        if d_set & ma_genres:
            overlap_count += 1
        if d_set == ma_genres:
            exact_match_count += 1
        jaccard_scores.append(len(d_set & ma_genres) / len(d_set | ma_genres))

        band_discogs_sets.setdefault(band, []).append((album, sorted(d_set), sorted(ma_genres)))

    print("=== 1. COUVERTURE & QUALITÉ SÉMANTIQUE DISCOGS ===")
    print(f"Total pochettes (dataset_ml)          : {total}")
    print(f"Fiches trouvées sur Discogs           : {found_on_discogs} ({found_on_discogs / total:.1%})")
    print(f"Fiches sans aucun 'style'             : {empty_raw_styles}")
    print(f"Albums exploitables après nettoyage   : {valid_after_cleaning} ({valid_after_cleaning / total:.1%})")
    print(f"Albums réduits au seul tag 'Heavy'    : {only_heavy_discogs} ({only_heavy_discogs / valid_after_cleaning:.1%})")

    print("\n=== 2. COMPARAISON AVEC METAL ARCHIVES (sur les albums exploitables) ===")
    print(f"Au moins 1 genre commun               : {overlap_count}/{valid_after_cleaning} ({overlap_count / valid_after_cleaning:.1%})")
    print(f"Ensemble de genres strictement égal   : {exact_match_count}/{valid_after_cleaning} ({exact_match_count / valid_after_cleaning:.1%})")
    print(f"Similarité de Jaccard moyenne         : {sum(jaccard_scores) / len(jaccard_scores):.3f}")

    print("\n=== 3. TOP 15 STYLES BRUTS REJETÉS PAR LE NETTOYAGE ===")
    for style, count in rejected_styles_counter.most_common(15):
        print(f"  - {style}: {count}")

    print("\n=== 4. EXEMPLES DE GROUPES OÙ DISCOGS VARIE SELON L'ALBUM ===")
    multi_variant_bands = [
        (band, albums)
        for band, albums in band_discogs_sets.items()
        if len(albums) >= 2 and len({tuple(a[1]) for a in albums}) >= 2
    ]
    print(f"Groupes multi-albums avec variation de genre sur Discogs : {len(multi_variant_bands)}")
    for band, albums in multi_variant_bands[:8]:
        ma_ref = albums[0][2]
        print(f"\n* {band} (Metal Archives fixe = {ma_ref}) :")
        for album_name, d_genres, _ in albums:
            print(f"    - {album_name} -> Discogs: {d_genres}")


if __name__ == "__main__":
    main()
