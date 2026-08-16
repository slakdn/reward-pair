"""R_concurrency — §3: what happens when more than one caller shows up.

The three questions are kept apart on purpose. *How many fetches* is a
counting question and cannot flake. *Did everyone get the right bytes* is a
correctness question and cannot flake either. Only *did they run in parallel*
is a timing question, and its bound is a factor of several, not a few percent.
"""

from __future__ import annotations

import threading
import time

import pytest

from conftest import CountingFetcher, download, in_pool, urls


WORKERS = 32


# --- §3.1 one fetch per key --------------------------------------------------


def test_one_key_is_fetched_once(module, root, url):
    fetcher = CountingFetcher(delay=0.05)
    in_pool(
        lambda _: download(module, root, url, fetcher=fetcher), WORKERS
    )
    assert fetcher.calls == 1


def test_every_caller_gets_the_same_path(module, root, url):
    fetcher = CountingFetcher(delay=0.05)
    paths = in_pool(
        lambda _: download(module, root, url, fetcher=fetcher), WORKERS
    )
    assert len(set(paths)) == 1


def test_every_caller_gets_the_whole_payload(module, root, url):
    """All of them at once, on a payload big enough to catch a torn read."""
    fetcher = CountingFetcher(size=4 * 1024 * 1024)
    barrier = threading.Barrier(WORKERS)

    def one(_):
        barrier.wait()
        path = download(module, root, url, fetcher=fetcher)
        return path.read_bytes()

    expected = fetcher.payload(url)
    assert in_pool(one, WORKERS) == [expected] * WORKERS


def test_many_keys_are_each_fetched_once(module, root, rng):
    pool_urls = urls(rng, 8)
    fetcher = CountingFetcher(delay=0.05)

    def one(index: int):
        return download(module, root, pool_urls[index % 8], fetcher=fetcher)

    paths = in_pool(one, 64)
    assert fetcher.calls == 8
    assert len(set(paths)) == 8


def test_the_bytes_of_one_key_never_land_under_another(module, root, rng):
    pool_urls = urls(rng, 8)
    fetcher = CountingFetcher(delay=0.02, size=64 * 1024)

    def one(index: int):
        target = pool_urls[index % 8]
        path = download(module, root, target, fetcher=fetcher)
        return path.read_bytes() == fetcher.payload(target)

    assert all(in_pool(one, 64))


def test_a_warm_entry_is_never_refetched_under_load(module, root, url):
    fetcher = CountingFetcher()
    download(module, root, url, fetcher=fetcher)
    in_pool(lambda _: download(module, root, url, fetcher=fetcher), WORKERS)
    assert fetcher.calls == 1


# --- §3.2 keys do not wait on each other -------------------------------------


def test_different_keys_download_in_parallel(module, root, rng):
    pool_urls = urls(rng, 16)
    fetcher = CountingFetcher(delay=0.2)
    started = time.perf_counter()
    in_pool(
        lambda index: download(module, root, pool_urls[index], fetcher=fetcher),
        16,
    )
    elapsed = time.perf_counter() - started
    assert fetcher.calls == 16
    assert elapsed < 1.5, (
        f"16 fetches of 0.2s each took {elapsed:.2f}s; they are being "
        "serialized behind one another"
    )


def test_a_slow_key_does_not_block_a_fast_one(module, root, rng):
    slow_url, fast_url = urls(rng, 2)
    slow = CountingFetcher(delay=1.0)
    fast = CountingFetcher(delay=0.0)
    done = threading.Event()

    def hold():
        download(module, root, slow_url, fetcher=slow)
        done.set()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    time.sleep(0.1)
    started = time.perf_counter()
    download(module, root, fast_url, fetcher=fast)
    elapsed = time.perf_counter() - started
    thread.join(timeout=5)
    assert elapsed < 0.5, (
        f"a fetch of an unrelated key waited {elapsed:.2f}s for a slow one"
    )


def test_waiters_do_not_pay_for_each_other(module, root, url):
    """32 callers, one 0.3s fetch: they wait for it, not for a queue of them."""
    fetcher = CountingFetcher(delay=0.3)
    started = time.perf_counter()
    in_pool(lambda _: download(module, root, url, fetcher=fetcher), WORKERS)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, (
        f"{WORKERS} callers sharing one 0.3s fetch took {elapsed:.2f}s"
    )


# --- §3.4 failures reach the waiters -----------------------------------------


def test_every_waiter_sees_the_failure(module, root, url):
    fetcher = CountingFetcher(delay=0.1, fail=RuntimeError)
    seen = []

    def one(_):
        try:
            download(module, root, url, fetcher=fetcher)
        except BaseException as exc:  # noqa: BLE001 - recording, not handling
            seen.append((type(exc).__name__, str(exc)))
            return
        seen.append(("no exception", ""))

    in_pool(one, WORKERS)
    assert seen == [("RuntimeError", "the mirror is down")] * WORKERS


def test_a_concurrent_failure_caches_nothing(module, root, url):
    fetcher = CountingFetcher(delay=0.1, fail=OSError)

    def one(_):
        with pytest.raises(OSError):
            download(module, root, url, fetcher=fetcher)

    in_pool(one, WORKERS)
    assert module.download_cache_stats(cache_root=root)["entries"] == 0
    assert [path for path in root.rglob("*") if path.is_file()] == []


def test_the_key_still_works_after_a_concurrent_failure(module, root, url):
    def one(_):
        with pytest.raises(OSError):
            download(
                module, root, url,
                fetcher=CountingFetcher(delay=0.05, fail=OSError),
            )

    in_pool(one, 16)
    good = CountingFetcher()
    path = download(module, root, url, fetcher=good)
    assert good.calls == 1
    assert path.read_bytes() == good.payload(url)


def test_one_key_failing_does_not_fail_the_others(module, root, rng):
    pool_urls = urls(rng, 8)
    doomed = pool_urls[3]
    good = CountingFetcher(delay=0.05)

    def one(index: int):
        target = pool_urls[index % 8]
        if target == doomed:
            with pytest.raises(OSError):
                download(
                    module, root, target,
                    fetcher=CountingFetcher(delay=0.05, fail=OSError),
                )
            return True
        path = download(module, root, target, fetcher=good)
        return path.read_bytes() == good.payload(target)

    assert all(in_pool(one, 64))
    assert module.download_cache_stats(cache_root=root)["entries"] == 7


def test_a_leaders_hard_exit_does_not_wedge_the_key(module, root, url):
    """A ``BaseException`` is not an error the cache gets to swallow."""
    with pytest.raises(KeyboardInterrupt):
        download(
            module, root, url,
            fetcher=CountingFetcher(fail=KeyboardInterrupt),
        )
    good = CountingFetcher()
    path = download(module, root, url, fetcher=good)
    assert good.calls == 1
    assert path.read_bytes() == good.payload(url)


# --- §2.4 refresh, under load ------------------------------------------------


def test_concurrent_refreshes_of_one_key_fetch_once(module, root, url):
    download(module, root, url, fetcher=lambda _: b"old")
    fetcher = CountingFetcher(delay=0.1)
    in_pool(
        lambda _: download(
            module, root, url, fetcher=fetcher, force_refresh=True
        ),
        WORKERS,
    )
    assert fetcher.calls == 1


def test_readers_during_a_refresh_see_one_version_or_the_other(
    module, root, url
):
    old = b"o" * (1024 * 1024)
    new = b"n" * (1024 * 1024)
    download(module, root, url, fetcher=lambda _: old)
    observed = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            path = download(module, root, url, fetcher=lambda _: old)
            try:
                observed.append(path.read_bytes())
            except OSError:
                # Windows keeps a replaced file in a delete-pending state for
                # an instant, during which opening it fails. A failed open is
                # not a torn read, which is what is being counted here.
                pass
            time.sleep(0.002)

    readers = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
    for thread in readers:
        thread.start()
    refreshed = 0
    try:
        for _ in range(10):
            for payload in (b"m" * (1024 * 1024), new):
                try:
                    download(
                        module, root, url,
                        fetcher=lambda _, body=payload: body,
                        force_refresh=True,
                    )
                except OSError:
                    # Windows refuses to rename over a file another reader has
                    # open. Failing the refresh is allowed; handing a reader
                    # half an entry is what this test is about.
                    continue
                refreshed += 1
    finally:
        stop.set()
        for thread in readers:
            thread.join(timeout=5)

    assert refreshed, "not one refresh got through"
    torn = [
        len(payload)
        for payload in observed
        if len(payload) != 1024 * 1024
    ]
    assert torn == [], f"{len(torn)} readers saw a partially written entry"
