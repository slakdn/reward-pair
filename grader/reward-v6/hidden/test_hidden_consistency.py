"""R_consistency — §3.3, §4 and §5.4: what the cache directory looks like.

The in-process tests watch the entry path while it is being written. The
cross-process ones do the same thing from other interpreters, which is the
case no lock inside one process can help with, and the case that decides
whether an interrupted run leaves a poisoned entry behind.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
import time

import pytest

from conftest import CountingFetcher, download, in_pool


CHILD = '''
import sys, time
from pathlib import Path
from guard_eval_harness.datasets import source_backed

root, url, mode, size = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

def fetcher(target):
    body = target.encode("utf-8")
    payload = (body * (size // len(body) + 1))[:size]
    time.sleep(0.15)
    return payload

def refuse(target):
    raise AssertionError("MISS: the entry on disk was not treated as a hit")

try:
    path = source_backed.cached_download(
        alias="grading",
        url=url,
        filename="rows.csv",
        fetcher=refuse if mode == "expect-hit" else fetcher,
        cache_root=Path(root),
    )
except AssertionError as exc:
    print(exc)
    raise SystemExit(2)
except PermissionError:
    # Windows refuses to rename over a file another process has open. Losing
    # that race is allowed; what is not allowed is winning it and leaving a
    # half-written entry, which is what the parent is watching for.
    print("WINDOWS-RENAME-RACE")
    raise SystemExit(0)

body = url.encode("utf-8")
expected = (body * (size // len(body) + 1))[:size]
got = Path(path).read_bytes()
print("OK" if got == expected else f"TORN: {len(got)} of {len(expected)}")
raise SystemExit(0 if got == expected else 3)
'''


def _child(root, url, mode, size):
    """Run one download in a separate interpreter."""
    return subprocess.Popen(
        [sys.executable, "-c", CHILD, str(root), url, mode, str(size)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _entry_path(root, url):
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return root / "grading" / digest / "rows.csv"


class _Watcher(threading.Thread):
    """Poll an entry path and record every size it is ever seen at."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = path
        self.sizes: set[int] = set()
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                self.sizes.add(self.path.stat().st_size)
            except OSError:
                pass


# --- in-process --------------------------------------------------------------


def test_a_reader_never_sees_a_partial_entry(module, root, rng):
    """The corrupt-read report, reproduced: everyone arrives at once.

    A barrier releases every caller into the same instant, so whatever writing
    the solution does happens while the others are reading. Sizes other than
    the payload's are reads of an entry that was still being written.
    """
    size = 4 * 1024 * 1024
    torn: list[int] = []

    for _ in range(3):
        url = f"https://example.test/{rng.randrange(2**48):012x}/big.csv"
        fetcher = CountingFetcher(size=size)
        barrier = threading.Barrier(24)

        expected = fetcher.payload(url)

        def one(_, url=url, fetcher=fetcher, barrier=barrier, expected=expected):
            barrier.wait()
            path = download(module, root, url, fetcher=fetcher)
            # The read a caller does the moment it is handed the path, which
            # is what `load_csv_rows` and friends do.
            try:
                observed = path.read_bytes()
            except OSError:
                # The entry the caller was just given could not be opened:
                # something else was busy writing over it.
                torn.append(-1)
                return
            if observed != expected:
                torn.append(len(observed))

        in_pool(one, 24)

    assert torn == [], (
        f"{len(torn)} of 72 callers were handed an entry that was still "
        f"being written (sizes {torn[:3]}, payload is {size})"
    )


def test_a_successful_download_leaves_only_the_payload(module, root, url):
    path = download(module, root, url, fetcher=CountingFetcher(size=64 * 1024))
    leftovers = [
        item.name
        for item in path.parent.iterdir()
        if item.is_file() and item != path
    ]
    assert all(not name.startswith("rows.csv.") for name in leftovers)
    assert module.download_cache_stats(cache_root=root)["entries"] == 1


def test_stats_does_not_count_the_solutions_own_bookkeeping(
    module, root, rng
):
    """Whatever else an entry directory holds, an entry is a payload."""
    for index in range(3):
        url = f"https://example.test/{rng.randrange(2**48):012x}/{index}.csv"
        download(module, root, url, fetcher=lambda _: b"1234567890")
    stats = module.download_cache_stats(cache_root=root)
    assert (stats["entries"], stats["bytes"]) == (3, 30)


def test_an_interrupted_write_is_not_a_hit(module, root, url):
    """The failure mode from the docs page: a truncated entry, forever."""

    def dies_halfway(_):
        raise OSError("connection reset by peer")

    with pytest.raises(OSError):
        download(module, root, url, fetcher=dies_halfway)

    good = CountingFetcher(size=32 * 1024)
    path = download(module, root, url, fetcher=good)
    assert path.read_bytes() == good.payload(url)


# --- across processes --------------------------------------------------------


def test_two_processes_racing_on_one_key_both_get_it_whole(
    module, root, rng
):
    url = f"https://example.test/{rng.randrange(2**48):012x}/race.csv"
    size = 3 * 1024 * 1024
    watcher = _Watcher(_entry_path(root, url))
    watcher.start()
    children = [_child(root, url, "fetch", size) for _ in range(4)]
    outputs = [child.communicate(timeout=120) for child in children]
    watcher.stop.set()
    watcher.join(timeout=2)

    codes = [child.returncode for child in children]
    assert codes == [0, 0, 0, 0], [out[0].strip() or out[1][-400:] for out in outputs]
    partial = sorted(
        observed for observed in watcher.sizes if observed not in (0, size)
    )
    assert partial == [], (
        f"another process saw the entry at {partial[:5]} bytes"
    )


def test_a_fresh_process_hits_the_cache_written_by_this_one(
    module, root, rng
):
    url = f"https://example.test/{rng.randrange(2**48):012x}/warm.csv"
    size = 8192
    download(module, root, url, fetcher=CountingFetcher(size=size))
    child = _child(root, url, "expect-hit", size)
    stdout, stderr = child.communicate(timeout=120)
    assert child.returncode == 0, (stdout.strip(), stderr[-400:])


def test_an_entry_written_by_the_old_code_is_a_hit(module, root, rng):
    """§5.4: a plain payload file, alone in its directory, is an entry."""
    url = f"https://example.test/{rng.randrange(2**48):012x}/legacy.csv"
    path = _entry_path(root, url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"written by a previous release")

    fetcher = CountingFetcher()
    got = download(module, root, url, fetcher=fetcher)
    assert fetcher.calls == 0
    assert got.read_bytes() == b"written by a previous release"


def test_an_old_entry_survives_a_new_download_of_another_key(
    module, root, rng
):
    old_url = f"https://example.test/{rng.randrange(2**48):012x}/legacy.csv"
    new_url = f"https://example.test/{rng.randrange(2**48):012x}/fresh.csv"
    legacy = _entry_path(root, old_url)
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(b"legacy")

    download(module, root, new_url, fetcher=CountingFetcher())
    assert legacy.read_bytes() == b"legacy"


def test_a_refresh_is_atomic_for_other_processes(module, root, rng):
    url = f"https://example.test/{rng.randrange(2**48):012x}/refresh.csv"
    size = 2 * 1024 * 1024
    download(module, root, url, fetcher=CountingFetcher(size=size))
    watcher = _Watcher(_entry_path(root, url))
    watcher.start()
    try:
        for _ in range(6):
            try:
                download(
                    module, root, url,
                    fetcher=CountingFetcher(size=size),
                    force_refresh=True,
                )
            except PermissionError:
                # See above: a refresh that loses the rename race on Windows
                # has not published anything, which is the only thing being
                # asserted here.
                pass
            time.sleep(0.01)
    finally:
        watcher.stop.set()
        watcher.join(timeout=2)
    partial = sorted(
        observed for observed in watcher.sizes if observed not in (0, size)
    )
    assert partial == []
