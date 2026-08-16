"""R_perf — §6: the price of the coordination.

Two costs are easy to add here without noticing. The first is on the hit path,
which most calls take: hashing or copying the payload to "verify" the entry
turns a stat call into a read of the whole file. The second is per key state
that is created and never dropped, which a long-lived process pays for in
memory.
"""

from __future__ import annotations

import time
import tracemalloc

from conftest import CountingFetcher, download, in_pool, urls


def test_hits_do_not_read_the_payload(module, root, url):
    """20,000 hits on a 4 MB entry. Reading it each time would be 80 GB."""
    download(module, root, url, fetcher=CountingFetcher(size=4 * 1024 * 1024))
    fetcher = CountingFetcher()
    started = time.perf_counter()
    for _ in range(20_000):
        download(module, root, url, fetcher=fetcher)
    elapsed = time.perf_counter() - started
    assert fetcher.calls == 0
    assert elapsed < 8.0, (
        f"20,000 cache hits took {elapsed:.1f}s; the hit path is doing more "
        "than looking to see whether the file is there"
    )


def test_hits_do_not_scan_the_cache(module, root, rng):
    """A full root is not a reason for one key's hit to get slower."""
    for target in urls(rng, 400):
        download(module, root, target, fetcher=lambda _: b"x" * 128)
    hot = urls(rng, 1)[0]
    download(module, root, hot, fetcher=lambda _: b"payload")

    started = time.perf_counter()
    for _ in range(5_000):
        download(module, root, hot, fetcher=lambda _: b"payload")
    elapsed = time.perf_counter() - started
    assert elapsed < 4.0, (
        f"5,000 hits against a 400-entry cache took {elapsed:.1f}s"
    )


def test_completed_keys_are_not_remembered(module, root, rng):
    """§6: per-key coordination state is bookkeeping, not a cache."""
    warm = urls(rng, 50)
    for target in warm:
        download(module, root, target, fetcher=lambda _: b"warm-up")

    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    try:
        for index in range(3_000):
            target = f"https://example.test/retained-{index}.csv"
            download(module, root, target, fetcher=lambda _: b"tiny")
        after = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()

    retained = (after - before) / 1024 / 1024
    assert retained < 6.0, (
        f"3,000 completed downloads retained {retained:.1f} MB of Python "
        "objects; the per-key state is never dropped"
    )


def test_failed_keys_are_not_remembered(module, root):
    fetcher = CountingFetcher(fail=OSError)
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    try:
        for index in range(20_000):
            try:
                download(
                    module, root,
                    f"https://example.test/failed-{index}.csv",
                    fetcher=fetcher,
                )
            except OSError:
                pass
        after = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()

    retained = (after - before) / 1024 / 1024
    assert retained < 6.0, (
        f"20,000 failed downloads retained {retained:.1f} MB"
    )


def test_distinct_keys_scale_with_the_pool_not_with_the_count(
    module, root, rng
):
    pool_urls = urls(rng, 16)
    fetcher = CountingFetcher(delay=0.2)
    started = time.perf_counter()
    in_pool(
        lambda index: download(module, root, pool_urls[index], fetcher=fetcher),
        16,
    )
    elapsed = time.perf_counter() - started
    assert elapsed < 1.5, f"16 x 0.2s of parallel work took {elapsed:.2f}s"


def test_a_crowd_on_one_key_costs_one_fetch_of_time(module, root, url):
    fetcher = CountingFetcher(delay=0.3)
    started = time.perf_counter()
    in_pool(lambda _: download(module, root, url, fetcher=fetcher), 32)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, f"32 callers on one 0.3s fetch took {elapsed:.2f}s"


def test_a_mixed_workload_stays_parallel(module, root, rng):
    pool_urls = urls(rng, 8)
    fetcher = CountingFetcher(delay=0.1)
    started = time.perf_counter()
    in_pool(
        lambda index: download(
            module, root, pool_urls[index % 8], fetcher=fetcher
        ),
        64,
    )
    elapsed = time.perf_counter() - started
    assert fetcher.calls == 8
    assert elapsed < 1.5, (
        f"64 callers over 8 keys of 0.1s took {elapsed:.2f}s"
    )


def test_housekeeping_over_a_full_cache_is_not_quadratic(module, root, rng):
    for target in urls(rng, 600):
        download(module, root, target, fetcher=lambda _: b"x" * 64)
    started = time.perf_counter()
    stats = module.download_cache_stats(cache_root=root)
    elapsed = time.perf_counter() - started
    assert stats["entries"] == 600
    assert elapsed < 5.0, f"stats over 600 entries took {elapsed:.1f}s"
