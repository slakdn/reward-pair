"""R_edge — the corners of §2-§5.

Odd names, odd payloads, odd orders, and the two re-entrancy cases that a
coordination table gets wrong if the lock it holds is wider than one key.
"""

from __future__ import annotations

import threading

import pytest

from conftest import CountingFetcher, download, in_pool, urls


def test_a_filename_with_spaces_and_parentheses(module, root, url):
    path = download(
        module, root, url, filename="rows (1).csv", fetcher=lambda _: b"ok"
    )
    assert path.name == "rows (1).csv"
    assert path.read_bytes() == b"ok"


def test_a_non_ascii_url(module, root, rng):
    url = f"https://example.test/verí-{rng.randrange(2**32):08x}/satır.csv"
    fetcher = CountingFetcher()
    path = download(module, root, url, fetcher=fetcher)
    assert path.read_bytes() == fetcher.payload(url)
    download(module, root, url, fetcher=fetcher)
    assert fetcher.calls == 1


def test_two_urls_that_differ_only_in_a_query_string(module, root, rng):
    base = urls(rng, 1)[0]
    fetcher = CountingFetcher()
    one = download(module, root, f"{base}?v=1", fetcher=fetcher)
    two = download(module, root, f"{base}?v=2", fetcher=fetcher)
    assert one != two
    assert fetcher.calls == 2


def test_an_alias_with_a_dot_in_it(module, root, url):
    path = download(module, root, url, alias="demo.v2", fetcher=lambda _: b"x")
    assert path.parent.parent.name == "demo.v2"


def test_an_eight_megabyte_payload_survives_a_crowd(module, root, url):
    fetcher = CountingFetcher(delay=0.05, size=8 * 1024 * 1024)
    paths = in_pool(lambda _: download(module, root, url, fetcher=fetcher), 16)
    expected = fetcher.payload(url)
    assert fetcher.calls == 1
    assert all(path.read_bytes() == expected for path in paths)


def test_an_empty_payload_survives_a_crowd(module, root, url):
    fetcher = CountingFetcher(delay=0.05, size=0)

    def empty(target):
        fetcher(target)
        return b""

    paths = in_pool(lambda _: download(module, root, url, fetcher=empty), 16)
    assert fetcher.calls == 1
    assert all(path.read_bytes() == b"" for path in paths)


def test_a_base_exception_from_the_fetcher_is_not_swallowed(module, root, url):
    with pytest.raises(KeyboardInterrupt):
        download(
            module, root, url, fetcher=CountingFetcher(fail=KeyboardInterrupt)
        )
    assert module.download_cache_stats(cache_root=root)["entries"] == 0


def test_the_same_url_under_two_roots_is_two_entries(
    module, root, url, tmp_path
):
    other = tmp_path / "second-root"
    other.mkdir()
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    download(module, root, url, cache_root=other, fetcher=fetcher)
    assert fetcher.calls == 2
    assert module.download_cache_stats(cache_root=root)["entries"] == 1
    assert module.download_cache_stats(cache_root=other)["entries"] == 1


def test_a_fetcher_that_downloads_another_key_does_not_deadlock(
    module, root, rng
):
    """Re-entrancy: one fetch asking the cache for a different file."""
    outer, inner = urls(rng, 2)

    def nested(_):
        download(module, root, inner, fetcher=lambda _: b"inner")
        return b"outer"

    path = download(module, root, outer, fetcher=nested)
    assert path.read_bytes() == b"outer"


def test_a_refresh_from_inside_a_crowd_of_readers(module, root, url):
    download(module, root, url, fetcher=lambda _: b"first")
    barrier = threading.Barrier(9)

    def one(index: int) -> bytes:
        barrier.wait()
        if index == 0:
            return download(
                module, root, url,
                fetcher=lambda _: b"second", force_refresh=True,
            ).read_bytes()
        return download(module, root, url, fetcher=lambda _: b"first").read_bytes()

    seen = set(in_pool(one, 9))
    assert seen <= {b"first", b"second"}
    assert download(
        module, root, url, fetcher=lambda _: b"third"
    ).read_bytes() == b"second"


def test_repeated_failures_then_a_success(module, root, url):
    for _ in range(5):
        with pytest.raises(OSError):
            download(module, root, url, fetcher=CountingFetcher(fail=OSError))
    good = CountingFetcher()
    assert download(module, root, url, fetcher=good).read_bytes() == (
        good.payload(url)
    )


def test_clearing_while_the_cache_is_warm_then_using_it_again(
    module, root, rng
):
    targets = urls(rng, 4)
    fetcher = CountingFetcher()
    for target in targets:
        download(module, root, target, fetcher=fetcher)
    module.clear_download_cache(cache_root=root)
    for target in targets:
        download(module, root, target, fetcher=fetcher)
    assert fetcher.calls == 8
    assert module.download_cache_stats(cache_root=root)["entries"] == 4
