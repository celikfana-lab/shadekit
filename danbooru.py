from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests


@dataclass
class Post:
    id: int
    file_url: Optional[str]
    large_file_url: Optional[str]
    preview_file_url: Optional[str]
    tag_string: str
    rating: str
    source: str = ""

    @property
    def best_url(self) -> Optional[str]:
        return self.file_url or self.large_file_url or self.preview_file_url


class DanbooruClient:
    """Small, rate-limited Danbooru client for a handful of test images.

    No credentials are required for public posts.  If you need authenticated
    access, set DANBOORU_LOGIN and DANBOORU_API_KEY in the environment; they are
    never logged or written to disk by this class.

    The API asks for a descriptive User-Agent containing your user id, and for
    polite rate limiting (about 1 request/second for longer sessions).
    """

    def __init__(
        self,
        user_agent: str,
        base_url: str = "https://danbooru.donmai.us",
        rate_limit: float = 1.0,
        timeout: float = 30.0,
        session: Optional[requests.Session] = None,
    ):
        if not user_agent or user_agent.lower().startswith(("python-requests", "curl")):
            raise ValueError("set a descriptive User-Agent, e.g. 'YourBot/1.0 (user #12345)'")
        self.base_url = base_url.rstrip("/")
        self.rate_limit = max(0.0, float(rate_limit))
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        self._last = 0.0
        login = os.getenv("DANBOORU_LOGIN")
        key = os.getenv("DANBOORU_API_KEY")
        if login and key:
            self.session.auth = (login, key)

    def _throttle(self) -> None:
        if self.rate_limit <= 0:
            return
        wait = self.rate_limit - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        self._throttle()
        url = f"{self.base_url}{path}"
        r = self.session.get(url, params=params, timeout=self.timeout)
        if r.status_code == 429:
            retry = float(r.headers.get("Retry-After", "2"))
            time.sleep(retry)
            self._last = time.monotonic()
            r = self.session.get(url, params=params, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def search(self, tags: str, limit: int = 5, page: int = 1) -> List[Post]:
        limit = max(1, min(int(limit), 20))  # keep test runs small
        data = self._get("/posts.json", {"tags": tags, "limit": limit, "page": page})
        out = []
        for row in data:
            out.append(
                Post(
                    id=int(row["id"]),
                    file_url=row.get("file_url"),
                    large_file_url=row.get("large_file_url"),
                    preview_file_url=row.get("preview_file_url"),
                    tag_string=row.get("tag_string", ""),
                    rating=row.get("rating", ""),
                    source=row.get("source", ""),
                )
            )
        return out

    def download(self, post: Post, dest_dir: str | Path, prefer: str = "file") -> Path:
        url = {
            "file": post.file_url,
            "large": post.large_file_url,
            "preview": post.preview_file_url,
        }.get(prefer) or post.best_url
        if not url:
            raise ValueError(f"post {post.id} has no downloadable URL")

        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        name = Path(urlparse(url).path).name or f"post-{post.id}.jpg"
        if not name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            name += ".jpg"
        out = dest / f"{post.id}-{name}"
        if out.exists():
            return out

        self._throttle()
        with self.session.get(url, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            with open(out, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
        return out

    def fetch(self, tags: str, dest_dir: str | Path, limit: int = 5, prefer: str = "file") -> List[Path]:
        paths = []
        for post in self.search(tags, limit=limit):
            try:
                paths.append(self.download(post, dest_dir, prefer=prefer))
            except Exception as exc:  # noqa: BLE001 - surface per-post failures
                print(f"skip post {post.id}: {exc}")
        return paths
