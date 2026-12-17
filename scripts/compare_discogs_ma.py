import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.genres_processing import audit_rejected_tags

DISCOGS_RAW_PATH = PROJECT_ROOT / "data" / "discogs_raw.json"
DISCOGS_CLEANED_PATH = PROJECT_ROOT / "data" / "dataset_discogs_cleaned.json"
DATASET_ML_PATH = PROJECT_ROOT / "data" / "dataset_ml.json"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_percentage(numerator: int, denominator: int) -> str:
    return f"{numerator / denominator:.1%}" if denominator else "0.0%"


def main() -> None:
    discogs_raw = load_json(DISCOGS_RAW_PATH)
    discogs_cleaned = load_json(DISCOGS_CLEANED_PATH)
    dataset_ml = load_json(DATASET_ML_PATH)

    ma_by_cover = {item["cover_path"]: item for item in dataset_ml}
    discogs_by_cover = {item["cover_path"]: item for item in discogs_cleaned}

    total_ma = len(dataset_ml)
    found_on_discogs = sum(
        1
        for item in dataset_ml
        if discogs_raw.get(f"{item['band']}|||{item['album']}") is not None
    )
    empty_raw_styles = sum(
        1
        for item in dataset_ml
        if (entry := discogs_raw.get(f"{item['band']}|||{item['album']}")) is not None
        and not entry.get("styles")
    )

    common_covers = [cp for cp in ma_by_cover if cp in discogs_by_cover]
    only_heavy_discogs = sum(
        1 for cp in common_covers if set(discogs_by_cover[cp]["genres"]) == {"Heavy"}
    )

    overlap_count = 0
    exact_match_count = 0
    jaccard_scores = []
    band_discogs_sets: dict[str, list[tuple[str, list[str], list[str]]]] = {}

    for cp in common_covers:
        ma_item = ma_by_cover[cp]
        d_item = discogs_by_cover[cp]

        ma_set = set(ma_item["genres"])
        d_set = set(d_item["genres"])

        if d_set & ma_set:
            overlap_count += 1
        if d_set == ma_set:
            exact_match_count += 1
        union_size = len(d_set | ma_set)
        jaccard_scores.append(len(d_set & ma_set) / union_size if union_size else 0.0)

        band_discogs_sets.setdefault(ma_item["band"], []).append(
            (ma_item["album"], sorted(d_set), sorted(ma_set))
        )

    valid_common = len(common_covers)

    print("=== 1. COUVERTURE & QUALITÉ SÉMANTIQUE DISCOGS ===")
    print(f"Total pochettes (dataset_ml)          : {total_ma}")
    print(f"Total pochettes (discogs_cleaned)     : {len(discogs_cleaned)}")
    print(f"Fiches trouvées sur Discogs           : {found_on_discogs} ({format_percentage(found_on_discogs, total_ma)})")
    print(f"Fiches sans aucun 'style'             : {empty_raw_styles}")
    print(f"Albums exploitables communs           : {valid_common} ({format_percentage(valid_common, total_ma)})")
    print(f"Albums réduits au seul tag 'Heavy'    : {only_heavy_discogs} ({format_percentage(only_heavy_discogs, valid_common)})")

    print("\n=== 2. COMPARAISON AVEC METAL ARCHIVES (sur les albums communs) ===")
    print(f"Au moins 1 genre commun               : {overlap_count}/{valid_common} ({format_percentage(overlap_count, valid_common)})")
    print(f"Ensemble de genres strictement égal   : {exact_match_count}/{valid_common} ({format_percentage(exact_match_count, valid_common)})")
    mean_jaccard = f"{sum(jaccard_scores) / len(jaccard_scores):.3f}" if jaccard_scores else "N/A"
    print(f"Similarité de Jaccard moyenne         : {mean_jaccard}")

    print("\n=== 3. TOP 15 STYLES BRUTS REJETÉS PAR LE NETTOYAGE ===")
    all_raw_styles = [
        style
        for entry in discogs_raw.values()
        if entry is not None
        for style in (entry.get("styles") or [])
    ]
    for style, count in audit_rejected_tags(all_raw_styles, top_n=15):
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
