"""R_core — §2 and §7: what the cache does when one thread is asking.

None of this is new behavior, and a solution that breaks it has traded the
working case for the concurrent one.
"""

from __future__ import annotations

import hashlib

import pytest

from conftest import CountingFetcher, download, urls


# --- hits and misses ---------------------------------------------------------


def test_a_miss_fetches_once(module, root, url):
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    assert fetcher.calls == 1
    assert fetcher.seen == [url]


def test_a_miss_returns_the_payload(module, root, url):
    fetcher = CountingFetcher()
    path = download(module, root, url, fetcher=fetcher)
    assert path.read_bytes() == fetcher.payload(url)


def test_a_hit_does_not_fetch(module, root, url):
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    download(module, root, url, fetcher=fetcher)
    download(module, root, url, fetcher=fetcher)
    assert fetcher.calls == 1


def test_a_hit_returns_the_same_path(module, root, url):
    fetcher = CountingFetcher()
    first = download(module, root, url, fetcher=fetcher)
    second = download(module, root, url, fetcher=fetcher)
    assert first == second


def test_the_return_value_is_the_payload_file(module, root, url):
    path = download(module, root, url, fetcher=CountingFetcher())
    assert path.is_file()
    assert path.name == "rows.csv"


# --- §2.1 layout -------------------------------------------------------------


def test_layout_is_alias_then_url_hash_then_filename(module, root, url):
    path = download(module, root, url, fetcher=CountingFetcher())
    assert path.parent.parent.name == "grading"
    assert path.parent.parent.parent == root


def test_the_directory_is_the_first_sixteen_hex_of_the_url_digest(
    module, root, url
):
    path = download(module, root, url, fetcher=CountingFetcher())
    expected = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    assert path.parent.name == expected


def test_two_urls_do_not_share_an_entry(module, root, rng):
    first, second = urls(rng, 2)
    fetcher = CountingFetcher()
    one = download(module, root, first, fetcher=fetcher)
    two = download(module, root, second, fetcher=fetcher)
    assert one != two
    assert fetcher.calls == 2
    assert one.read_bytes() == fetcher.payload(first)
    assert two.read_bytes() == fetcher.payload(second)


def test_two_aliases_do_not_share_an_entry(module, root, url):
    fetcher = CountingFetcher()
    one = download(module, root, url, alias="alpha", fetcher=fetcher)
    two = download(module, root, url, alias="beta", fetcher=fetcher)
    assert one != two
    assert fetcher.calls == 2


def test_two_filenames_share_a_directory(module, root, url):
    fetcher = CountingFetcher()
    one = download(module, root, url, filename="a.csv", fetcher=fetcher)
    two = download(module, root, url, filename="b.csv", fetcher=fetcher)
    assert one.parent == two.parent
    assert fetcher.calls == 2


def test_the_cache_root_argument_is_honored(module, root, url, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    download(module, root, url, cache_root=other, fetcher=fetcher)
    assert fetcher.calls == 2
    assert list(other.rglob("rows.csv"))


# --- §2.2 payload rules ------------------------------------------------------


def test_an_empty_payload_is_a_real_entry(module, root, url):
    path = download(module, root, url, fetcher=lambda _: b"")
    assert path.read_bytes() == b""
    sentinel = CountingFetcher()
    download(module, root, url, fetcher=sentinel)
    assert sentinel.calls == 0


def test_a_bytearray_payload_is_accepted(module, root, url):
    path = download(module, root, url, fetcher=lambda _: bytearray(b"abc"))
    assert path.read_bytes() == b"abc"


def test_a_non_bytes_payload_raises_type_error(module, root, url):
    with pytest.raises(TypeError):
        download(module, root, url, fetcher=lambda _: "not bytes")


def test_a_non_bytes_payload_caches_nothing(module, root, url):
    with pytest.raises(TypeError):
        download(module, root, url, fetcher=lambda _: ["not", "bytes"])
    assert module.download_cache_stats(cache_root=root)["entries"] == 0


def test_the_fetcher_receives_the_url_positionally(module, root, url):
    seen = []
    download(module, root, url, fetcher=lambda got: seen.append(got) or b"x")
    assert seen == [url]


# --- §2.4 refresh ------------------------------------------------------------


def test_force_refresh_fetches_again(module, root, url):
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    download(module, root, url, fetcher=fetcher, force_refresh=True)
    assert fetcher.calls == 2


def test_force_refresh_replaces_the_bytes(module, root, url):
    download(module, root, url, fetcher=lambda _: b"old")
    path = download(module, root, url, fetcher=lambda _: b"new" * 100,
                    force_refresh=True)
    assert path.read_bytes() == b"new" * 100


def test_force_refresh_on_a_cold_cache_is_just_a_fetch(module, root, url):
    fetcher = CountingFetcher()
    path = download(module, root, url, fetcher=fetcher, force_refresh=True)
    assert fetcher.calls == 1
    assert path.read_bytes() == fetcher.payload(url)


# --- §4 failure --------------------------------------------------------------


def test_a_failed_fetch_propagates(module, root, url):
    with pytest.raises(RuntimeError, match="the mirror is down"):
        download(module, root, url, fetcher=CountingFetcher(fail=RuntimeError))


def test_a_failed_fetch_caches_nothing(module, root, url):
    with pytest.raises(RuntimeError):
        download(module, root, url, fetcher=CountingFetcher(fail=RuntimeError))
    assert module.download_cache_stats(cache_root=root)["entries"] == 0


def test_a_failed_fetch_leaves_no_files_at_all(module, root, url):
    with pytest.raises(OSError):
        download(module, root, url, fetcher=CountingFetcher(fail=OSError))
    assert [path for path in root.rglob("*") if path.is_file()] == []


def test_the_call_after_a_failure_is_a_miss(module, root, url):
    with pytest.raises(OSError):
        download(module, root, url, fetcher=CountingFetcher(fail=OSError))
    good = CountingFetcher()
    path = download(module, root, url, fetcher=good)
    assert good.calls == 1
    assert path.read_bytes() == good.payload(url)


def test_a_failed_refresh_keeps_the_previous_entry(module, root, url):
    download(module, root, url, fetcher=lambda _: b"still good")
    with pytest.raises(OSError):
        download(
            module, root, url,
            fetcher=CountingFetcher(fail=OSError), force_refresh=True,
        )
    path = download(module, root, url, fetcher=CountingFetcher(fail=OSError))
    assert path.read_bytes() == b"still good"


def test_a_failure_on_one_key_does_not_disturb_another(module, root, rng):
    first, second = urls(rng, 2)
    good = CountingFetcher()
    download(module, root, first, fetcher=good)
    with pytest.raises(OSError):
        download(module, root, second, fetcher=CountingFetcher(fail=OSError))
    assert download(module, root, first, fetcher=good).read_bytes() == (
        good.payload(first)
    )
    assert good.calls == 1


# --- §7 housekeeping ---------------------------------------------------------


def test_stats_counts_entries_and_bytes(module, root, rng):
    first, second = urls(rng, 2)
    download(module, root, first, fetcher=lambda _: b"12345")
    download(module, root, second, fetcher=lambda _: b"678")
    stats = module.download_cache_stats(cache_root=root)
    assert (stats["entries"], stats["bytes"]) == (2, 8)


def test_stats_on_an_empty_root(module, root):
    stats = module.download_cache_stats(cache_root=root)
    assert (stats["entries"], stats["bytes"]) == (0, 0)


def test_stats_on_a_missing_root(module, tmp_path):
    missing = tmp_path / "never-created"
    assert module.download_cache_stats(cache_root=missing)["entries"] == 0


def test_clear_removes_everything_and_counts_aliases(module, root, rng):
    first, second = urls(rng, 2)
    download(module, root, first, alias="alpha", fetcher=lambda _: b"a")
    download(module, root, second, alias="beta", fetcher=lambda _: b"b")
    assert module.clear_download_cache(cache_root=root) == 2
    assert module.download_cache_stats(cache_root=root)["entries"] == 0


def test_clear_removes_one_alias(module, root, rng):
    first, second = urls(rng, 2)
    download(module, root, first, alias="alpha", fetcher=lambda _: b"a")
    download(module, root, second, alias="beta", fetcher=lambda _: b"b")
    assert module.clear_download_cache("beta", cache_root=root) == 1
    assert module.download_cache_stats(cache_root=root)["entries"] == 1


def test_clear_on_a_missing_alias_is_zero(module, root):
    assert module.clear_download_cache("nothing-here", cache_root=root) == 0


def test_clear_on_a_missing_root_is_zero(module, tmp_path):
    assert module.clear_download_cache(cache_root=tmp_path / "gone") == 0


def test_clear_rejects_an_alias_that_escapes_the_root(module, root):
    with pytest.raises(ValueError):
        module.clear_download_cache("../..", cache_root=root)


def test_the_cache_works_again_after_being_cleared(module, root, url):
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    module.clear_download_cache(cache_root=root)
    path = download(module, root, url, fetcher=fetcher)
    assert fetcher.calls == 2
    assert path.read_bytes() == fetcher.payload(url)
