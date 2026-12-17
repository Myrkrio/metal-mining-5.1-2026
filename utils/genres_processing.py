import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Synonymes directs ou variantes orthographiques vers leur forme canonique
EXACT_MAPPINGS: Dict[str, str] = {
    "nwobhm": "Heavy",
    "djent": "Progressive",
    "crossover": "Thrash",
    "death 'n' roll": "Death",
    "avantgarde": "Avant-garde",
}

# Genres autonomes spécifiquement Metal (valides même sans le suffixe "Metal")
STANDALONE_METAL_GENRES: Dict[str, str] = {
    "metalcore": "Metalcore",
    "deathcore": "Deathcore",
    "grindcore": "Grindcore",
    "goregrind": "Goregrind",
    "thrash": "Thrash",
    "avant-garde": "Avant-garde",
}

# Adjectifs descriptifs purs ou faux genres qui ne constituent pas une racine Metal valide
INVALID_METAL_ROOTS = {
    # Adjectifs descriptifs purs
    "atmospheric", "blackened", "brutal", "depressive", "epic",
    "melodic", "raw", "slam", "technical", "extreme", "modern", "old school",
    # Faux genres ou styles non-metal collés devant 'Metal'
    "darkwave", "various", "experimental", "acoustic", "cappella",
    "ebm", "electronic", "glam", "mathcore", "neoclassical", "oi!",
    "powerviolence", "rac", "noise", "noisecore", "shred", "punk", "hardcore",
}


# Stoppe la propagation du suffixe 'Metal' à travers un '/' (ex: 'Rock / Heavy Metal')
STOP_PROPAGATION_PATTERN = re.compile(
    r"\b(rock|punk|core|grind|wave|darkwave|folk|ambient|jazz|pop|hardcore|industrial|noise|crust)\b$"
)


def _canonical_format(root: str) -> str:
    """Met en forme canonique un genre racine."""
    cleaned = root.strip()
    if cleaned.lower() in ("avantgarde", "avant-garde"):
        return "Avant-garde"
    return cleaned.capitalize() if cleaned.islower() else cleaned


def _propagate_metal_suffix(slash_parts: List[str]) -> List[str]:
    """
    Propage le suffixe 'Metal' de droite à gauche sur les genres séparés par '/'.
    Exemple : ['Heavy', 'Speed', 'Power Metal'] -> ['Heavy Metal', 'Speed Metal', 'Power Metal']
    """
    result: List[str] = []
    propagate_metal = False

    for part in reversed(slash_parts):
        part_clean = part.strip()
        part_lower = part_clean.lower()

        if not part_clean:
            continue

        if re.search(r"[-\s]metal$", part_lower):
            propagate_metal = True
            result.append(part_clean)
        elif (
            part_lower in STANDALONE_METAL_GENRES
            or part_lower in EXACT_MAPPINGS
            or STOP_PROPAGATION_PATTERN.search(part_lower)
        ):
            propagate_metal = False
            result.append(part_clean)
        elif propagate_metal:
            result.append(f"{part_clean} Metal")
        else:
            result.append(part_clean)

    return list(reversed(result))


def _reduce_genre(raw_genre: str) -> Optional[str]:
    """
    Réduit un tag brut à sa racine Metal canonique, ou renvoie None s'il est hors périmètre.
    """
    genre = re.sub(r"\s+", " ", raw_genre).strip()
    genre_lower = genre.lower()

    if not genre:
        return None

    # --- BRANCHE A : Le tag porte explicitement le marqueur 'Metal' ou '-Metal' ---
    if re.search(r"[-\s]metal$", genre_lower):
        # Retrait générique du suffixe 'Metal' ou '-Metal'
        without_metal = re.sub(r"[-\s]+metal$", "", genre, flags=re.IGNORECASE).strip()
        if not without_metal:
            return None

        # Vérifie si ce qui précède 'Metal' est un synonyme connu (ex: 'Crossover Metal')
        without_lower = without_metal.lower()
        for key, mapped_value in EXACT_MAPPINGS.items():
            if without_lower == key or without_lower.endswith(f" {key}"):
                return mapped_value

        # Extraction du dernier token (en conservant 'Avant-garde' intact)
        last_token = without_metal.split()[-1]
        if last_token.lower() not in ("avantgarde", "avant-garde"):
            last_token = re.sub(r"^post-", "", last_token, flags=re.IGNORECASE)

        if not last_token or last_token.lower() in INVALID_METAL_ROOTS:
            return None

        return _canonical_format(last_token)


    # --- BRANCHE B : Le tag n'a PAS le suffixe 'Metal' (liste blanche stricte) ---
    for key, mapped_value in EXACT_MAPPINGS.items():
        if genre_lower == key or genre_lower.endswith(f" {key}"):
            return mapped_value

    for key, canonical_value in STANDALONE_METAL_GENRES.items():
        if genre_lower == key or genre_lower.endswith(f" {key}"):
            return canonical_value

    return None


def clean_genre_string(genre_str: str) -> List[str]:
    """
    Nettoie une chaîne de genres brute en une liste dédupliquée de genres racines Metal.
    """
    if not genre_str:
        return []

    all_genres: List[str] = []

    for period_part in genre_str.split(";"):
        cleaned = re.sub(r"\s*\([^)]*\)", "", period_part)
        cleaned = re.sub(r"\s+with\s+.*$", "", cleaned, flags=re.IGNORECASE).strip()

        if not cleaned:
            continue

        for comma_part in cleaned.split(","):
            comma_part = comma_part.strip()
            if not comma_part:
                continue

            slash_parts = [p.strip() for p in comma_part.split("/") if p.strip()]
            expanded_parts = _propagate_metal_suffix(slash_parts)

            for part in expanded_parts:
                reduced = _reduce_genre(part)
                if reduced:
                    all_genres.append(reduced)

    deduplicated: List[str] = []
    seen = set()
    for genre in all_genres:
        key = genre.lower()
        if key not in seen:
            deduplicated.append(genre)
            seen.add(key)

    return deduplicated


def clean_genres_file(input_file: str, output_file: str) -> Dict[str, List[str]]:
    input_path = Path(input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned_data: Dict[str, List[str]] = {}

    for band_name, genre_value in data.items():
        if not genre_value:
            continue
        cleaned_genres = clean_genre_string(genre_value)
        if cleaned_genres:
            cleaned_data[band_name] = cleaned_genres

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, indent=2, ensure_ascii=False)

    return cleaned_data


def audit_rejected_tags(raw_tags: Iterable[str], top_n: int = 20) -> List[Tuple[str, int]]:
    rejected = Counter()
    for tag in raw_tags:
        if tag and not clean_genre_string(tag):
            rejected[tag.strip()] += 1
    return rejected.most_common(top_n)


def load_ml_dataset(dataset_path: str) -> List[Dict]:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_genres_stats(dataset: List[Dict]) -> Dict:
    total_covers = len(dataset)
    genre_counter: Counter = Counter()
    genres_per_cover_counter: Counter = Counter()

    for entry in dataset:
        genres = entry.get("genres") or []
        genres_per_cover_counter[len(genres)] += 1
        genre_counter.update(genres)

    sorted_genres = [g for g, _ in genre_counter.most_common()]
    genre_counts = {g: genre_counter[g] for g in sorted_genres}
    genres_per_cover = dict(sorted(genres_per_cover_counter.items()))

    index = {g: i for i, g in enumerate(sorted_genres)}
    n = len(sorted_genres)
    cooccurrence_counts = [[0] * n for _ in range(n)]

    for entry in dataset:
        genres = entry.get("genres") or []
        for g1 in genres:
            i = index[g1]
            for g2 in genres:
                j = index[g2]
                cooccurrence_counts[i][j] += 1

    cooccurrence_pct = [
        [
            (cooccurrence_counts[i][j] / genre_counts[sorted_genres[i]]) * 100.0
            if genre_counts[sorted_genres[i]] > 0
            else 0.0
            for j in range(n)
        ]
        for i in range(n)
    ]

    return {
        "total_covers": total_covers,
        "sorted_genres": sorted_genres,
        "genre_counts": genre_counts,
        "genres_per_cover": genres_per_cover,
        "cooccurrence_counts": cooccurrence_counts,
        "cooccurrence_pct": cooccurrence_pct,
    }


def merge_rare_genres(
    ml_dataset: List[Dict],
    min_samples: int = 50,
    min_ratio: float = 0.005,
) -> Tuple[List[Dict], Dict[str, Any]]:
    total_covers = len(ml_dataset)
    if total_covers == 0:
        return [], {"threshold": 0, "mapping": {}, "unmapped_genres": [], "dropped_covers": 0}

    threshold = max(min_samples, int(min_ratio * total_covers))

    genre_counter: Counter = Counter()
    for entry in ml_dataset:
        genres = entry.get("genres") or []
        genre_counter.update(genres)

    rare_genres = {g for g, c in genre_counter.items() if c < threshold}
    major_genres = {g for g, c in genre_counter.items() if c >= threshold}

    if not major_genres:
        raise ValueError(
            f"Aucun genre n'atteint le seuil de {threshold} covers "
            f"(min_samples={min_samples}, min_ratio={min_ratio})."
        )

    cooccurrence: Dict[str, Counter] = {g: Counter() for g in rare_genres}
    for entry in ml_dataset:
        genres = entry.get("genres") or []
        present_major = [g for g in genres if g in major_genres]
        for g_rare in genres:
            if g_rare in rare_genres:
                cooccurrence[g_rare].update(present_major)

    mapping: Dict[str, List[str]] = {}
    unmapped_genres: List[str] = []

    for g_rare in sorted(rare_genres, key=lambda g: genre_counter[g], reverse=True):
        counts = cooccurrence[g_rare]
        if not counts:
            mapping[g_rare] = []
            unmapped_genres.append(g_rare)
        else:
            max_cooc = max(counts.values())
            mapping[g_rare] = sorted([g for g, c in counts.items() if c == max_cooc])

    updated_dataset: List[Dict] = []
    dropped_covers = 0

    for entry in ml_dataset:
        genres = entry.get("genres") or []
        merged: List[str] = []
        for g in genres:
            targets = mapping[g] if g in mapping else [g]
            for target in targets:
                if target not in merged:
                    merged.append(target)

        if merged:
            updated_entry = dict(entry)
            updated_entry["genres"] = merged
            updated_dataset.append(updated_entry)
        else:
            dropped_covers += 1

    report: Dict[str, Any] = {
        "threshold": threshold,
        "mapping": mapping,
        "unmapped_genres": unmapped_genres,
        "dropped_covers": dropped_covers,
    }

    return updated_dataset, report
