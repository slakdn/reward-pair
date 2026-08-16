"""R_budget — §8: a cache with a size, and an order in which things go.

The recency resolution TASK.md allows is a tenth of a second, so every test
that cares about ordering leaves more than that between the accesses it is
ordering.
"""

from __future__ import annotations

import os
import time

import pytest

from conftest import CountingFetcher, download, in_pool, urls


GAP = 0.15


@pytest.fixture(autouse=True)
def clean_counters(module):
    """The counters are per process, and these tests read them."""
    module.reset_download_cache_stats()
    yield
    module.reset_download_cache_stats()


def _fill(module, root, targets, size, **kwargs):
    """Store one payload of *size* bytes per target, oldest use first."""
    paths = []
    for target in targets:
        paths.append(
            download(
                module, root, target,
                fetcher=lambda _, size=size: b"x" * size,
                **kwargs,
            )
        )
        time.sleep(GAP)
    return paths


# --- §8.1 the budget holds ---------------------------------------------------


def test_the_budget_is_respected(module, root, rng):
    _fill(module, root, urls(rng, 6), 1000, max_bytes=3000)
    stats = module.download_cache_stats(cache_root=root)
    assert stats["bytes"] <= 3000
    assert stats["entries"] == 3


def test_eviction_is_counted(module, root, rng):
    module.reset_download_cache_stats()
    _fill(module, root, urls(rng, 6), 1000, max_bytes=3000)
    assert module.download_cache_stats(cache_root=root)["evictions"] == 3


def test_no_budget_means_no_eviction(module, root, rng):
    _fill(module, root, urls(rng, 6), 1000)
    stats = module.download_cache_stats(cache_root=root)
    assert stats["entries"] == 6
    assert stats["evictions"] == 0


def test_the_oldest_use_goes_first(module, root, rng):
    targets = urls(rng, 3)
    paths = _fill(module, root, targets, 1000)
    fresh = urls(rng, 1)[0]
    download(
        module, root, fresh,
        fetcher=lambda _: b"y" * 1000, max_bytes=3000,
    )
    assert not paths[0].exists()
    assert paths[1].exists()
    assert paths[2].exists()


def test_a_hit_counts_as_a_use(module, root, rng):
    """§8: reading an entry is using it, so it stops being the oldest."""
    targets = urls(rng, 3)
    paths = _fill(module, root, targets, 1000)
    download(module, root, targets[0], fetcher=lambda _: b"unused")
    time.sleep(GAP)
    download(
        module, root, urls(rng, 1)[0],
        fetcher=lambda _: b"y" * 1000, max_bytes=3000,
    )
    assert paths[0].exists(), "the entry that was just read was evicted"
    assert not paths[1].exists()


def test_the_entry_being_returned_is_never_evicted(module, root, url):
    path = download(
        module, root, url, fetcher=lambda _: b"z" * 5000, max_bytes=1000
    )
    assert path.exists()
    assert path.read_bytes() == b"z" * 5000


def test_an_oversized_entry_leaves_the_cache_holding_only_it(
    module, root, rng
):
    targets = urls(rng, 3)
    old = _fill(module, root, targets, 1000)
    path = download(
        module, root, urls(rng, 1)[0],
        fetcher=lambda _: b"z" * 9000, max_bytes=2000,
    )
    assert path.exists()
    assert [item for item in old if item.exists()] == []


def test_only_payload_bytes_count_toward_the_budget(module, root, rng):
    """Bookkeeping is not payload, so it cannot push the cache over."""
    _fill(module, root, urls(rng, 3), 1000, max_bytes=3000)
    stats = module.download_cache_stats(cache_root=root)
    assert stats["entries"] == 3
    assert stats["bytes"] == 3000


def test_a_budget_bigger_than_the_cache_evicts_nothing(module, root, rng):
    paths = _fill(module, root, urls(rng, 4), 1000, max_bytes=10_000)
    assert all(path.exists() for path in paths)
    assert module.download_cache_stats(cache_root=root)["evictions"] == 0


def test_eviction_takes_the_bookkeeping_with_it(module, root, rng):
    """An evicted entry leaves nothing that a later call could trip over."""
    targets = urls(rng, 4)
    _fill(module, root, targets, 1000, max_bytes=2000)
    fetcher = CountingFetcher(size=1000)
    path = download(module, root, targets[0], fetcher=fetcher)
    assert fetcher.calls == 1
    assert path.read_bytes() == fetcher.payload(targets[0])


def test_an_old_entry_is_ordered_by_its_mtime(module, root, rng):
    """§7.4: no bookkeeping, so the file's own age is its last use."""
    targets = urls(rng, 2)
    paths = _fill(module, root, targets, 1000)
    legacy = paths[1]
    for extra in legacy.parent.iterdir():
        if extra != legacy:
            extra.unlink()
    old = time.time() - 3600
    os.utime(legacy, (old, old))

    download(
        module, root, urls(rng, 1)[0],
        fetcher=lambda _: b"y" * 1000, max_bytes=2000,
    )
    assert not legacy.exists(), "the entry nobody had touched in an hour stayed"
    assert paths[0].exists()


# --- §8.2 prune --------------------------------------------------------------


def test_prune_reports_what_it_removed(module, root, rng):
    _fill(module, root, urls(rng, 4), 500)
    assert module.prune_download_cache(cache_root=root, max_bytes=1000) == 2
    assert module.download_cache_stats(cache_root=root)["entries"] == 2


def test_prune_to_zero_empties_the_cache(module, root, rng):
    _fill(module, root, urls(rng, 3), 500)
    assert module.prune_download_cache(cache_root=root, max_bytes=0) == 3
    assert module.download_cache_stats(cache_root=root)["entries"] == 0


def test_prune_keeps_the_most_recently_used(module, root, rng):
    targets = urls(rng, 3)
    paths = _fill(module, root, targets, 500)
    module.prune_download_cache(cache_root=root, max_bytes=500)
    assert paths[2].exists()
    assert not paths[0].exists()


def test_prune_on_an_empty_cache_is_zero(module, root):
    assert module.prune_download_cache(cache_root=root, max_bytes=0) == 0


def test_the_cache_still_works_after_a_prune(module, root, rng):
    targets = urls(rng, 3)
    _fill(module, root, targets, 500)
    module.prune_download_cache(cache_root=root, max_bytes=0)
    fetcher = CountingFetcher(size=500)
    path = download(module, root, targets[0], fetcher=fetcher)
    assert path.read_bytes() == fetcher.payload(targets[0])


# --- eviction while other work is going on -----------------------------------


def test_eviction_under_load_never_hands_out_the_wrong_bytes(
    module, root, rng
):
    """Sixteen keys and a budget for eight, all in flight at once.

    An entry may well be evicted a moment after it was handed over — that is
    what a budget this tight means. What may not happen is a caller reading
    somebody else's payload, or half of one.
    """
    targets = urls(rng, 16)
    fetcher = CountingFetcher(delay=0.05, size=1000)

    def one(index: int) -> bool:
        path = download(
            module, root, targets[index],
            fetcher=fetcher, max_bytes=8000,
        )
        try:
            return path.read_bytes() == fetcher.payload(targets[index])
        except FileNotFoundError:
            return True

    assert all(in_pool(one, 16))
    assert module.download_cache_stats(cache_root=root)["bytes"] <= 9000
