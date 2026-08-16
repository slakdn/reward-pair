"""R_counters — §9: the cache has to be able to say what it did.

Every test resets first, so the numbers are about the calls the test made and
nothing else. The exact ones are exact: a counter that is approximately right
under concurrency is a counter nobody can alert on.
"""

from __future__ import annotations

import time

import pytest

from conftest import CountingFetcher, download, in_pool, urls


@pytest.fixture(autouse=True)
def clean_counters(module):
    module.reset_download_cache_stats()
    yield
    module.reset_download_cache_stats()


def test_the_documented_keys_are_all_there(module, root):
    stats = module.download_cache_stats(cache_root=root)
    assert set(stats) == {
        "entries", "bytes", "hits", "misses", "coalesced",
        "refreshes", "evictions", "errors",
    }


def test_a_miss_is_a_miss(module, root, url):
    download(module, root, url, fetcher=CountingFetcher())
    stats = module.download_cache_stats(cache_root=root)
    assert (stats["misses"], stats["hits"]) == (1, 0)


def test_a_hit_is_a_hit(module, root, url):
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    download(module, root, url, fetcher=fetcher)
    download(module, root, url, fetcher=fetcher)
    stats = module.download_cache_stats(cache_root=root)
    assert (stats["misses"], stats["hits"]) == (1, 2)


def test_a_forced_refresh_is_a_refresh(module, root, url):
    download(module, root, url, fetcher=CountingFetcher())
    download(module, root, url, fetcher=CountingFetcher(), force_refresh=True)
    stats = module.download_cache_stats(cache_root=root)
    assert stats["refreshes"] == 1
    assert stats["misses"] == 1


def test_a_failure_is_an_error(module, root, url):
    with pytest.raises(OSError):
        download(module, root, url, fetcher=CountingFetcher(fail=OSError))
    assert module.download_cache_stats(cache_root=root)["errors"] == 1


def test_errors_do_not_count_as_misses_of_anything_else(module, root, rng):
    first, second = urls(rng, 2)
    with pytest.raises(OSError):
        download(module, root, first, fetcher=CountingFetcher(fail=OSError))
    download(module, root, second, fetcher=CountingFetcher())
    stats = module.download_cache_stats(cache_root=root)
    assert (stats["errors"], stats["misses"], stats["hits"]) == (1, 1, 0)


def test_thirty_two_callers_report_one_miss_and_thirty_one_coalesced(
    module, root, url
):
    fetcher = CountingFetcher(delay=0.2)
    in_pool(lambda _: download(module, root, url, fetcher=fetcher), 32)
    stats = module.download_cache_stats(cache_root=root)
    assert (stats["misses"], stats["coalesced"]) == (1, 31)


def test_the_counters_add_up_under_a_mixed_load(module, root, rng):
    targets = urls(rng, 4)
    fetcher = CountingFetcher(delay=0.05)

    def one(index: int):
        download(module, root, targets[index % 4], fetcher=fetcher)

    in_pool(one, 64)
    stats = module.download_cache_stats(cache_root=root)
    assert stats["misses"] == 4
    assert stats["misses"] + stats["coalesced"] + stats["hits"] == 64


def test_counters_are_exact_across_repeated_storms(module, root, rng):
    for target in urls(rng, 3):
        fetcher = CountingFetcher(delay=0.1)
        in_pool(lambda _, t=target, f=fetcher: download(
            module, root, t, fetcher=f
        ), 16)
    stats = module.download_cache_stats(cache_root=root)
    assert (stats["misses"], stats["coalesced"]) == (3, 45)


def test_evictions_are_counted(module, root, rng):
    for target in urls(rng, 5):
        download(
            module, root, target,
            fetcher=lambda _: b"x" * 1000, max_bytes=2000,
        )
        time.sleep(0.15)
    assert module.download_cache_stats(cache_root=root)["evictions"] == 3


def test_a_stale_hit_is_a_hit(module, root, url):
    download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    download(
        module, root, url,
        fetcher=CountingFetcher(delay=0.3), ttl=0.1, allow_stale=True,
    )
    stats = module.download_cache_stats(cache_root=root)
    assert stats["hits"] == 1


def test_a_background_refresh_counts_as_a_refresh(module, root, url):
    download(module, root, url, fetcher=lambda _: b"old")
    time.sleep(0.25)
    download(
        module, root, url,
        fetcher=lambda _: b"new", ttl=0.1, allow_stale=True,
    )
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if module.download_cache_stats(cache_root=root)["refreshes"] >= 1:
            break
        time.sleep(0.02)
    assert module.download_cache_stats(cache_root=root)["refreshes"] == 1


def test_reset_zeroes_the_counters_and_keeps_the_cache(module, root, url):
    download(module, root, url, fetcher=CountingFetcher())
    module.reset_download_cache_stats()
    stats = module.download_cache_stats(cache_root=root)
    assert stats["entries"] == 1
    assert [stats[name] for name in
            ("hits", "misses", "coalesced", "refreshes", "evictions", "errors")
            ] == [0] * 6


def test_entries_and_bytes_are_about_the_directory_not_the_process(
    module, root, tally, rng
):
    """A restart forgets the counters and remembers the files."""
    from conftest import spawn

    target = urls(rng, 1)[0]
    child = spawn(root, tally, target, delay=0.0, size=4096)
    child.communicate(timeout=120)
    stats = module.download_cache_stats(cache_root=root)
    assert stats["entries"] == 1
    assert stats["bytes"] == 4096
    assert stats["misses"] == 0
