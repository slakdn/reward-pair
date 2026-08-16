"""R_freshness — §5: ttl, stale-while-revalidate, and what a restart knows.

Time is the only thing these tests are allowed to assume, so the ttls are
tenths of a second and the waits are generous multiples of them.
"""

from __future__ import annotations

import os
import time

import pytest

from conftest import CountingFetcher, download, in_pool, spawn, urls


def _settle(path, expected, seconds=5.0):
    """Wait for a background refresh to land, or give up and report."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if path.read_bytes() == expected:
                return True
        except OSError:
            pass
        time.sleep(0.02)
    return False


# --- §5.1 ttl ----------------------------------------------------------------


def test_no_ttl_never_goes_stale(module, root, url):
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    time.sleep(0.2)
    download(module, root, url, fetcher=fetcher)
    assert fetcher.calls == 1


def test_a_fresh_entry_is_not_refetched(module, root, url):
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher, ttl=60)
    download(module, root, url, fetcher=fetcher, ttl=60)
    assert fetcher.calls == 1


def test_a_stale_entry_is_refetched(module, root, url):
    download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    path = download(module, root, url, fetcher=lambda _: b"new", ttl=0.1)
    assert path.read_bytes() == b"new"


def test_reading_an_entry_does_not_make_it_younger(module, root, url):
    """§5.1: the clock runs from the fetch, not from the last read."""
    download(module, root, url, fetcher=lambda _: b"old")
    for _ in range(5):
        time.sleep(0.06)
        download(module, root, url, fetcher=lambda _: b"old")
    path = download(module, root, url, fetcher=lambda _: b"new", ttl=0.2)
    assert path.read_bytes() == b"new"


def test_a_stale_refetch_counts_as_a_refresh(module, root, url):
    module.reset_download_cache_stats()
    download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    download(module, root, url, fetcher=lambda _: b"new", ttl=0.1)
    assert module.download_cache_stats(cache_root=root)["refreshes"] == 1


def test_a_failed_stale_refetch_keeps_the_old_entry(module, root, url):
    path = download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    with pytest.raises(OSError):
        download(
            module, root, url,
            fetcher=CountingFetcher(fail=OSError), ttl=0.1,
        )
    assert path.read_bytes() == b"old"


# --- §5.2 stale while revalidate ---------------------------------------------


def test_allow_stale_returns_the_old_bytes_immediately(module, root, url):
    download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    started = time.perf_counter()
    path = download(
        module, root, url,
        fetcher=CountingFetcher(delay=1.0), ttl=0.1, allow_stale=True,
    )
    elapsed = time.perf_counter() - started
    assert path.read_bytes() == b"old"
    assert elapsed < 0.5, (
        f"a stale hit waited {elapsed:.2f}s for the refresh behind it"
    )


def test_allow_stale_refreshes_behind_the_caller(module, root, url):
    path = download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    download(
        module, root, url,
        fetcher=lambda _: b"new", ttl=0.1, allow_stale=True,
    )
    assert _settle(path, b"new"), "the background refresh never landed"


def test_the_refreshed_bytes_are_what_later_calls_get(module, root, url):
    path = download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    download(
        module, root, url,
        fetcher=lambda _: b"new", ttl=0.1, allow_stale=True,
    )
    assert _settle(path, b"new")
    again = download(module, root, url, fetcher=lambda _: b"newer", ttl=60)
    assert again.read_bytes() == b"new"


def test_only_one_background_refresh_per_key(module, root, url):
    download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    fetcher = CountingFetcher(delay=0.4)
    in_pool(
        lambda _: download(
            module, root, url, fetcher=fetcher, ttl=0.1, allow_stale=True
        ),
        16,
    )
    time.sleep(1.0)
    assert fetcher.calls == 1, (
        f"{fetcher.calls} background refreshes were started for one key"
    )


def test_a_background_refresh_failure_reaches_nobody(module, root, url):
    path = download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    served = download(
        module, root, url,
        fetcher=CountingFetcher(fail=RuntimeError), ttl=0.1, allow_stale=True,
    )
    assert served.read_bytes() == b"old"
    time.sleep(0.5)
    assert path.read_bytes() == b"old"


def test_a_background_refresh_failure_is_counted(module, root, url):
    module.reset_download_cache_stats()
    download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    download(
        module, root, url,
        fetcher=CountingFetcher(fail=RuntimeError), ttl=0.1, allow_stale=True,
    )
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if module.download_cache_stats(cache_root=root)["errors"] >= 1:
            break
        time.sleep(0.05)
    assert module.download_cache_stats(cache_root=root)["errors"] >= 1


def test_allow_stale_on_a_fresh_entry_changes_nothing(module, root, url):
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    download(module, root, url, fetcher=fetcher, ttl=60, allow_stale=True)
    time.sleep(0.3)
    assert fetcher.calls == 1


def test_allow_stale_on_a_cold_cache_still_fetches(module, root, url):
    fetcher = CountingFetcher()
    path = download(
        module, root, url, fetcher=fetcher, ttl=0.1, allow_stale=True
    )
    assert fetcher.calls == 1
    assert path.read_bytes() == fetcher.payload(url)


# --- §5.3 across a restart ---------------------------------------------------


def test_an_old_entry_is_stale_by_its_mtime(module, root, url):
    """§7.4: nothing recorded, so the file's own age answers the question."""
    path = download(module, root, url, fetcher=lambda _: b"old")
    for extra in path.parent.iterdir():
        if extra != path:
            extra.unlink()
    old = time.time() - 3600
    os.utime(path, (old, old))
    fresh = download(module, root, url, fetcher=lambda _: b"new", ttl=60)
    assert fresh.read_bytes() == b"new"


def test_an_old_entry_within_its_ttl_is_still_a_hit(module, root, url):
    path = download(module, root, url, fetcher=lambda _: b"old")
    for extra in path.parent.iterdir():
        if extra != path:
            extra.unlink()
    fetcher = CountingFetcher()
    assert download(
        module, root, url, fetcher=fetcher, ttl=3600
    ).read_bytes() == b"old"
    assert fetcher.calls == 0


def test_freshness_written_by_another_process_is_read_back(
    module, root, tally, rng
):
    """A restart is another process: the ttl clock has to be on disk."""
    target = urls(rng, 1)[0]
    child = spawn(root, tally, target, delay=0.0)
    child.communicate(timeout=120)
    time.sleep(0.3)

    fetcher = CountingFetcher()
    download(module, root, target, fetcher=fetcher, ttl=60)
    assert fetcher.calls == 0, (
        "an entry another process fetched a moment ago was treated as stale"
    )
    download(module, root, target, fetcher=fetcher, ttl=0.1)
    assert fetcher.calls == 1
