"""R_crossproc — §4: the cache root belongs to the machine, not the process.

Every test here starts real interpreters. Nothing inspects how the candidate
coordinates them: the children only call ``cached_download`` and report what
they got, and the fetch count is a file they all append to.
"""

from __future__ import annotations

import time

from conftest import fetches, payload_for, spawn


def _wait(children, timeout=120):
    """Collect every child, returning (returncode, stdout, stderr) triples."""
    result = []
    for child in children:
        stdout, stderr = child.communicate(timeout=timeout)
        result.append((child.returncode, stdout.strip(), stderr[-400:]))
    return result


def _ok(outcomes):
    """Every child either succeeded or lost a Windows rename race."""
    return all(
        code == 0 and ("OK" in out or "WINDOWS-RENAME-RACE" in out)
        for code, out, _ in outcomes
    )


# --- §4.1 one fetch per key --------------------------------------------------


def test_four_processes_fetch_one_key_once(root, tally, url):
    outcomes = _wait([spawn(root, tally, url) for _ in range(4)])
    assert _ok(outcomes), outcomes
    assert fetches(tally) == 1


def test_every_process_gets_the_whole_payload(root, tally, url):
    outcomes = _wait(
        [spawn(root, tally, url, size=2 * 1024 * 1024) for _ in range(4)]
    )
    assert [out.splitlines()[-1] for _, out, _ in outcomes] == ["OK"] * 4, (
        outcomes
    )


def test_eight_processes_over_four_keys(root, tally, rng):
    from conftest import urls

    targets = urls(rng, 4)
    outcomes = _wait(
        [spawn(root, tally, targets[index % 4]) for index in range(8)]
    )
    assert _ok(outcomes), outcomes
    assert fetches(tally) == 4


def test_different_keys_do_not_wait_for_each_other(root, tally, rng):
    from conftest import urls

    targets = urls(rng, 4)
    started = time.perf_counter()
    outcomes = _wait([spawn(root, tally, target, delay=1.0) for target in targets])
    elapsed = time.perf_counter() - started
    assert _ok(outcomes), outcomes
    assert elapsed < 3.5, (
        f"four unrelated downloads of 1s each took {elapsed:.1f}s across "
        "processes"
    )


def test_a_warm_entry_is_a_hit_in_another_process(root, tally, url):
    assert _ok(_wait([spawn(root, tally, url, delay=0.0)]))
    outcomes = _wait([spawn(root, tally, url, mode="expect-hit")])
    assert [code for code, _, _ in outcomes] == [0], outcomes
    assert fetches(tally) == 1


def test_the_payload_another_process_wrote_is_readable_at_once(
    module, root, tally, url
):
    from conftest import download

    assert _ok(_wait([spawn(root, tally, url, delay=0.0)]))

    def refuse(_):
        raise AssertionError("should have been a hit")

    path = download(module, root, url, fetcher=refuse)
    assert path.read_bytes() == payload_for(url)


# --- §4.2 the holder dies ----------------------------------------------------


def test_a_killed_holder_does_not_wedge_the_key(module, root, tally, url):
    """The CI report: a job is killed mid-download, the next one sits there."""
    from conftest import CountingFetcher, download

    child = spawn(root, tally, url, delay=60.0)
    try:
        assert child.stdout.readline().strip() == "FETCHING"
        time.sleep(0.2)
    finally:
        child.kill()
        child.wait(timeout=30)

    fetcher = CountingFetcher(size=1024)
    started = time.perf_counter()
    path = download(module, root, url, fetcher=fetcher)
    elapsed = time.perf_counter() - started

    assert elapsed < 10.0, (
        f"the next caller waited {elapsed:.1f}s for a process that is gone"
    )
    assert path.read_bytes() == fetcher.payload(url)


def test_a_killed_holder_leaves_no_entry_behind(module, root, tally, url):
    child = spawn(root, tally, url, delay=60.0, size=4 * 1024 * 1024)
    try:
        assert child.stdout.readline().strip() == "FETCHING"
        time.sleep(0.2)
    finally:
        child.kill()
        child.wait(timeout=30)

    assert module.download_cache_stats(cache_root=root)["entries"] == 0


def test_the_key_works_for_another_process_after_a_kill(root, tally, url):
    child = spawn(root, tally, url, delay=60.0)
    try:
        assert child.stdout.readline().strip() == "FETCHING"
        time.sleep(0.2)
    finally:
        child.kill()
        child.wait(timeout=30)

    outcomes = _wait([spawn(root, tally, url, delay=0.0)], timeout=60)
    assert _ok(outcomes), outcomes


# --- §6.1 across processes ---------------------------------------------------


def test_a_failing_child_leaves_nothing_on_disk(module, root, tally, url):
    outcomes = _wait([spawn(root, tally, url, mode="fail", delay=0.0)])
    assert [code for code, _, _ in outcomes] == [4], outcomes
    assert module.download_cache_stats(cache_root=root)["entries"] == 0
    assert [path.name for path in root.rglob("*") if path.is_file()] == []


def test_a_failure_in_one_process_does_not_stop_the_next(root, tally, url):
    _wait([spawn(root, tally, url, mode="fail", delay=0.0)])
    outcomes = _wait([spawn(root, tally, url, delay=0.0)])
    assert _ok(outcomes), outcomes
    assert fetches(tally) == 2


def test_a_successful_download_leaves_no_locks_behind(
    module, root, tally, url
):
    """Whatever coordination is on disk, it is gone once the work is."""
    assert _ok(_wait([spawn(root, tally, url, delay=0.0)]))
    leftovers = sorted(
        path.name
        for path in root.rglob("*")
        if path.is_file() and path.name != "rows.csv"
    )
    lockish = [
        name for name in leftovers
        if "lock" in name.lower() or "tmp" in name.lower()
        or name.endswith(".part")
    ]
    assert lockish == [], f"left behind after a clean download: {lockish}"


def test_two_processes_refreshing_at_once_leave_a_whole_entry(
    root, tally, url
):
    assert _ok(_wait([spawn(root, tally, url, delay=0.0)]))
    outcomes = _wait(
        [spawn(root, tally, url, mode="refresh", delay=0.2) for _ in range(3)]
    )
    assert _ok(outcomes), outcomes
