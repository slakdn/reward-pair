"""Shared fixtures for the v5 hidden grading suite.

Everything the suite touches is either named in TASK.md §1 or is one of the two
module attributes §5.2 pins (``_cache_root``, ``urllib_request``). Nothing
inspects how the candidate coordinated anything: a lock, a future, a file lock,
an event per key — all of it grades the same, and only what callers observe is
asserted.

The random seed arrives through ``GEH_EVAL_SEED``, freshly drawn by the
evaluator. URLs, payload sizes and worker counts derive from it, so a solution
cannot be written against the workloads it will be graded on.
"""

from __future__ import annotations

import os
import random
import threading
import time

import pytest


def _seed() -> int:
    """Read the evaluator-supplied seed."""
    raw = os.environ.get("GEH_EVAL_SEED")
    if raw is None:
        raise RuntimeError("GEH_EVAL_SEED is not set; run via evaluate.py")
    return int(raw)


@pytest.fixture(scope="session")
def rng() -> random.Random:
    """Deterministic-per-run source of randomness."""
    return random.Random(_seed())


@pytest.fixture
def root(tmp_path):
    """A private cache root for one test."""
    target = tmp_path / "download-cache"
    target.mkdir()
    return target


@pytest.fixture
def url(rng: random.Random) -> str:
    """A URL nobody could have baked into a solution."""
    return f"https://example.test/{rng.randrange(2**48):012x}/rows.csv"


def urls(rng: random.Random, count: int) -> list[str]:
    """``count`` distinct URLs."""
    return [
        f"https://example.test/{rng.randrange(2**48):012x}/rows-{index}.csv"
        for index in range(count)
    ]


class CountingFetcher:
    """A fetcher that is slow, counted, thread-safe and URL-dependent.

    The payload embeds the URL, so a solution that mixes two keys up is caught
    by the bytes rather than by a call count.
    """

    def __init__(
        self,
        *,
        delay: float = 0.0,
        size: int = 4096,
        fail: type[BaseException] | None = None,
        message: str = "the mirror is down",
    ) -> None:
        self.delay = delay
        self.size = size
        self.fail = fail
        self.message = message
        self.calls = 0
        self.seen: list[str] = []
        self._lock = threading.Lock()

    def payload(self, url: str) -> bytes:
        """The bytes this URL always resolves to."""
        body = url.encode("utf-8")
        return (body * (self.size // len(body) + 1))[: self.size]

    def __call__(self, url: str) -> bytes:
        with self._lock:
            self.calls += 1
            self.seen.append(url)
        if self.delay:
            time.sleep(self.delay)
        if self.fail is not None:
            raise self.fail(self.message)
        return self.payload(url)


def download(module, root, url, **kwargs):
    """Call ``cached_download`` with this suite's usual arguments."""
    params = {
        "alias": "grading",
        "url": url,
        "filename": "rows.csv",
        "cache_root": root,
    }
    params.update(kwargs)
    return module.cached_download(**params)


def in_pool(worker, count: int, *, threads: int | None = None) -> list:
    """Run ``worker(i)`` for ``i`` in ``range(count)`` on a thread pool."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=threads or count) as pool:
        return list(pool.map(worker, range(count)))


@pytest.fixture
def module():
    """The candidate's ``source_backed`` module."""
    from guard_eval_harness.datasets import source_backed

    return source_backed


class FakeResponse:
    """The context-manager-with-``read()`` shape ``urlopen`` returns."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc_info):
        self.exited += 1
        return False

    def read(self) -> bytes:
        return self.payload
