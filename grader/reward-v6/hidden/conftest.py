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


# --- other processes ---------------------------------------------------------
#
# §4 is about a cache root shared between interpreters, so these have to be
# real ones. The child announces what it is doing on stdout, appends one line
# per fetch to a tally file the parent counts, and never assumes anything about
# how the candidate coordinates: only that `cached_download` is importable and
# takes the arguments §1 says it takes.

CHILD = '''
import sys, time
from pathlib import Path
from guard_eval_harness.datasets.source_backed import cached_download

root, tally, url, delay, size, mode = (
    Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3],
    float(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
)

def payload_for(target):
    body = target.encode("utf-8")
    return (body * (size // len(body) + 1))[:size]

def fetcher(target):
    with open(tally, "a") as handle:
        handle.write("fetch\\n")
    print("FETCHING", flush=True)
    time.sleep(delay)
    if mode == "fail":
        raise OSError("the mirror is down")
    return payload_for(target)

def refuse(target):
    print("MISS", flush=True)
    raise AssertionError("the entry on disk should have been a hit")

try:
    path = cached_download(
        alias="grading",
        url=url,
        filename="rows.csv",
        fetcher=refuse if mode == "expect-hit" else fetcher,
        cache_root=root,
        force_refresh=(mode == "refresh"),
    )
except AssertionError as exc:
    print("MISS: %s" % exc, flush=True)
    raise SystemExit(2)
except PermissionError:
    # Windows will not rename over a file another process has open. Losing
    # that race is allowed; publishing half an entry is not.
    print("WINDOWS-RENAME-RACE", flush=True)
    raise SystemExit(0)
except OSError as exc:
    print("ERROR: %s" % exc, flush=True)
    raise SystemExit(4)

got = Path(path).read_bytes()
print("OK" if got == payload_for(url) else "TORN %d" % len(got), flush=True)
raise SystemExit(0 if got == payload_for(url) else 3)
'''


def spawn(root, tally, url, *, delay=0.5, size=64 * 1024, mode="fetch"):
    """Start one child interpreter against the shared cache root."""
    import subprocess
    import sys

    return subprocess.Popen(
        [
            sys.executable, "-c", CHILD, str(root), str(tally), url,
            str(delay), str(size), mode,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def fetches(tally) -> int:
    """How many fetches every process has done between them so far."""
    from pathlib import Path

    path = Path(tally)
    if not path.exists():
        return 0
    return len([line for line in path.read_text().splitlines() if line])


def payload_for(url: str, size: int = 64 * 1024) -> bytes:
    """The bytes the child fetcher resolves *url* to."""
    body = url.encode("utf-8")
    return (body * (size // len(body) + 1))[:size]


@pytest.fixture
def tally(tmp_path):
    """Where children record their fetches."""
    return tmp_path / "fetch-tally.txt"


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
