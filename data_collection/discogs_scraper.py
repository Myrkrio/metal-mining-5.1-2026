"""
Discogs REST API client for fetching album-level genres and styles.
"""

import json
import os
import time
from typing import Any

import requests
from dotenv import load_dotenv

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
    ) -> dict[str, dict[str, Any] | None]:
        """
        Fetch Discogs metadata for a list of (artist, album) pairs with optional
        incremental JSON caching. Keys are formatted as 'artist|||album'.
        """
        results: dict[str, dict[str, Any] | None] = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                results = json.load(f)

        processed_since_save = 0
        for artist, album in items:
            key = f"{artist}|||{album}"
            if key in results:
                continue

            try:
                results[key] = self.search_album(artist, album)
            except requests.RequestException as exc:
                print(f"[WARN] Failed for {artist} - {album}: {exc}")
                results[key] = None

            processed_since_save += 1
            if cache_path and processed_since_save >= save_every:
                self._save_cache(cache_path, results)
                processed_since_save = 0

        if cache_path:
            self._save_cache(cache_path, results)

        return results

    @staticmethod
    def _save_cache(path: str, data: dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    client = DiscogsClient()
    username = client.check_connection()
    print(f"Connexion à l'API Discogs établie (utilisateur : {username}).")

    '''
    with open("data/dataset_ml.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    pairs = [(item["artist"], item["album"]) for item in dataset]
    client.fetch_batch(pairs, cache_path="data/discogs_raw.json")
    '''
