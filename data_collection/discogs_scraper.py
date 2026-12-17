"""
Discogs REST API client for fetching album-level genres and styles.
"""

import argparse
import json
import os
import re
import time
from typing import Any

import requests
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

DISCOGS_SEARCH_URL = "https://api.discogs.com/database/search"
DISCOGS_IDENTITY_URL = "https://api.discogs.com/oauth/identity"
DEFAULT_USER_AGENT = "MetalMiningPAO/1.0 +https://github.com/insa-rouen"


class DiscogsClient:
    """Wrapper around the Discogs database search API with rate-limit handling."""

    def __init__(
        self,
        token: str | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        min_delay: float = 1.05,
        timeout: int = 10,
    ) -> None:
        self.token = token or os.getenv("DISCOGS_TOKEN")
        if not self.token:
            raise ValueError(
                "DISCOGS_TOKEN is missing. Set it in your .env file or pass it explicitly."
            )

        self.min_delay = min_delay
        self.timeout = timeout
        self._last_request_ts = 0.0

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Authorization": f"Discogs token={self.token}",
            }
        )

    def check_connection(self) -> str:
        """Verify API token validity and return the authenticated username."""
        data = self._get(DISCOGS_IDENTITY_URL, params={})
        return data.get("username", "unknown")

    def _wait_for_rate_limit(self) -> None:
        elapsed = time.time() - self._last_request_ts
        if elapsed < self.min_delay:
            time.sleep(self.min_delay - elapsed)

    def _get(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        self._wait_for_rate_limit()
        response = self.session.get(url, params=params, timeout=self.timeout)
        self._last_request_ts = time.time()

        remaining = response.headers.get("X-Discogs-Ratelimit-Remaining")
        if remaining is not None and int(remaining) <= 2:
            time.sleep(5.0)

        if response.status_code == 429:
            retry_after = int(response.headers.get("Retry-After", 60))
            time.sleep(retry_after)
            return self._get(url, params)

        response.raise_for_status()
        return response.json()

    def search_album(self, artist: str, album: str) -> dict[str, Any] | None:
        """
        Search for an album on Discogs. Tries 'master' releases first to avoid
        reissue duplicates, then falls back to 'release'.
        """
        for entity_type in ("master", "release"):
            params = {
                "artist": artist,
                "release_title": album,
                "type": entity_type,
                "per_page": 3,
            }
            data = self._get(DISCOGS_SEARCH_URL, params)
            results = data.get("results", [])
            if results:
                top = results[0]
                return {
                    "discogs_id": top.get("id"),
                    "type": entity_type,
                    "title": top.get("title"),
                    "year": top.get("year"),
                    "genres": top.get("genre", []),
                    "styles": top.get("style", []),
                }
        return None

    def fetch_batch(
        self,
        items: list[tuple[str, str]],
        cache_path: str | None = None,
        save_every: int = 25,
        retry_null: bool = False,
        dry_run: bool = False,
    ) -> dict[str, dict[str, Any] | None]:
        """
        Fetch Discogs metadata for a list of (artist, album) pairs with optional
        incremental JSON caching and a single-line live progress bar.
        """
        results: dict[str, dict[str, Any] | None] = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                results = json.load(f)

        if retry_null:
            pending = [(a, b) for a, b in items if results.get(f"{a}|||{b}") is None]
        else:
            pending = [(a, b) for a, b in items if f"{a}|||{b}" not in results]

        found = sum(1 for v in results.values() if v is not None)
        missing = sum(1 for v in results.values() if v is None)
        errors = 0

        est_minutes = (len(pending) * 1.6) / 60
        print(f"Total albums ciblés   : {len(items)}")
        print(f"Déjà en cache         : {len(results)} ({found} trouvés, {missing} absents)")
        print(f"Restants à scraper    : {len(pending)} (~{est_minutes:.0f} min estimées)")

        if dry_run or not pending:
            if not pending:
                print("Cache déjà complet, aucune requête nécessaire.")
            return results

        processed_since_save = 0
        progress = tqdm(pending, desc="Discogs", unit="album")
        for artist, album in progress:
            key = f"{artist}|||{album}"
            try:
                info = self.search_album(artist, album)
                results[key] = info
                if info is not None:
                    found += 1
                else:
                    missing += 1
            except requests.RequestException:
                results[key] = None
                errors += 1

            processed_since_save += 1
            if cache_path and processed_since_save >= save_every:
                self._save_cache(cache_path, results)
                processed_since_save = 0

            progress.set_postfix(
                trouvés=found,
                absents=missing,
                erreurs=errors,
                refresh=False,
            )

        if cache_path:
            self._save_cache(cache_path, results)

        return results

    @staticmethod
    def _save_cache(path: str, data: dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


def collect_all_album_pairs(
    dataset_ml_path: str = "data/dataset_ml.json",
    covers_dir: str = "data/covers",
    bands_genres_path: str = "data/bands_genres.json",
) -> list[tuple[str, str]]:
    """
    Collect unique (band, album) pairs from dataset_ml.json and complete with any
    remaining cover images in data/covers/ (even if absent/null in Metal Archives).
    """
    pairs: set[tuple[str, str]] = set()
    covered_paths: set[str] = set()

    if os.path.exists(dataset_ml_path):
        with open(dataset_ml_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        for item in dataset:
            pairs.add((item["band"], item["album"]))
            if item.get("cover_path"):
                covered_paths.add(os.path.abspath(item["cover_path"]))

    normalized_bands: dict[str, str] = {}
    if os.path.exists(bands_genres_path):
        with open(bands_genres_path, "r", encoding="utf-8") as f:
            bands_data = json.load(f)
        normalized_bands = {
            re.sub(r'[<>:"/\\|?*]', "_", band): band for band in bands_data
        }

    if os.path.exists(covers_dir):
        for filename in os.listdir(covers_dir):
            if not filename.lower().endswith(".jpg"):
                continue
            full_path = os.path.abspath(os.path.join(covers_dir, filename))
            if full_path in covered_paths:
                continue

            stem = os.path.splitext(filename)[0]
            if " - " not in stem:
                continue

            tokens = stem.split(" - ")
            band_name = None
            album_name = None
            for i in range(1, len(tokens)):
                cand = " - ".join(tokens[:i]).strip()
                if cand in normalized_bands:
                    band_name = normalized_bands[cand]
                    album_name = " - ".join(tokens[i:]).strip()
                    break

            if band_name is None:
                band_name = tokens[0].strip()
                album_name = " - ".join(tokens[1:]).strip()

            if band_name and album_name:
                pairs.add((band_name, album_name))

    return sorted(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Incremental Discogs album metadata scraper.")
    parser.add_argument(
        "--cache",
        default="data/discogs_raw.json",
        help="Path to Discogs JSON cache (default: data/discogs_raw.json)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=25,
        help="Save cache every N requests (default: 25)",
    )
    parser.add_argument(
        "--retry-null",
        action="store_true",
        help="Also retry entries currently stored as null in cache",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show cache vs pending stats without sending search requests",
    )
    args = parser.parse_args()

    client = DiscogsClient()
    username = client.check_connection()
    print(f"Connexion à l'API Discogs établie (utilisateur : {username}).")

    pairs = collect_all_album_pairs()
    results = client.fetch_batch(
        pairs,
        cache_path=args.cache,
        save_every=args.save_every,
        retry_null=args.retry_null,
        dry_run=args.dry_run,
    )
    found_count = sum(1 for v in results.values() if v is not None)
    print(f"Terminé : {found_count}/{len(results)} albums trouvés sur Discogs.")
