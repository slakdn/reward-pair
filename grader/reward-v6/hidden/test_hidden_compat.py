"""R_compat — §5: the callers, tests and entries that already exist.

Everything here passes on the *starting* repository. That is the point: this
component measures what the solution did not break, so a rewrite that is
beautiful under load and quietly changed the signature scores zero on it.
"""

from __future__ import annotations

import inspect
import json
from unittest import mock

import pytest

from conftest import FakeResponse


PAYLOAD = b"id,text,label\n1,hello,0\n2,world,1\n"


@pytest.fixture
def offline(module, root):
    """Redirect the cache root and the network the way the old tests do."""
    response = FakeResponse(PAYLOAD)
    with mock.patch.object(
        module, "_cache_root", return_value=root
    ), mock.patch.object(
        module.urllib_request, "urlopen", return_value=response
    ) as urlopen:
        yield urlopen, response


# --- §5.1 the existing signature ---------------------------------------------


def test_the_three_keyword_call_still_works(module, offline, url):
    path = module.cached_download(alias="demo", url=url, filename="rows.csv")
    assert path.read_bytes() == PAYLOAD


def test_the_three_keyword_call_still_caches(module, offline, url):
    urlopen, _ = offline
    module.cached_download(alias="demo", url=url, filename="rows.csv")
    module.cached_download(alias="demo", url=url, filename="rows.csv")
    assert urlopen.call_count == 1


def test_the_arguments_are_still_keyword_only(module, url):
    signature = inspect.signature(module.cached_download)
    positional = [
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind
        in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    assert positional == []


def test_the_new_parameters_are_optional(module):
    signature = inspect.signature(module.cached_download)
    for name in ("fetcher", "force_refresh", "cache_root"):
        assert name in signature.parameters, f"§1 requires {name}"
        assert signature.parameters[name].default is not inspect.Parameter.empty


def test_the_defaults_are_the_documented_ones(module):
    signature = inspect.signature(module.cached_download)
    assert signature.parameters["fetcher"].default is None
    assert signature.parameters["force_refresh"].default is False
    assert signature.parameters["cache_root"].default is None


# --- §5.2 the existing test seams --------------------------------------------


def test_the_cache_root_indirection_is_still_consulted(module, offline, url):
    """``tests/test_datasets_source_backed.py`` patches this by name."""
    path = module.cached_download(alias="demo", url=url, filename="rows.csv")
    assert "demo" in path.parts


def test_the_urlopen_indirection_is_still_consulted(module, offline, url):
    urlopen, _ = offline
    module.cached_download(alias="demo", url=url, filename="rows.csv")
    assert urlopen.call_count == 1
    assert urlopen.call_args.args[0] == url


# --- §5.3 the default fetcher ------------------------------------------------


def test_the_download_timeout_is_still_passed(module, offline, url):
    urlopen, _ = offline
    module.cached_download(alias="demo", url=url, filename="rows.csv")
    assert urlopen.call_args.kwargs.get("timeout") == module._DOWNLOAD_TIMEOUT


def test_the_response_is_still_used_as_a_context_manager(
    module, offline, url
):
    _, response = offline
    module.cached_download(alias="demo", url=url, filename="rows.csv")
    assert response.entered == 1
    assert response.exited == 1


def test_an_explicit_fetcher_skips_the_network(module, offline, url):
    urlopen, _ = offline
    path = module.cached_download(
        alias="demo", url=url, filename="rows.csv",
        fetcher=lambda _: b"from the fetcher",
    )
    assert urlopen.call_count == 0
    assert path.read_bytes() == b"from the fetcher"


# --- the four callers in the repository --------------------------------------


def test_load_csv_rows_still_reads_through_the_cache(module, offline, url):
    rows = module.load_csv_rows(alias="demo", url=url, filename="rows.csv")
    assert rows == [
        {"id": "1", "text": "hello", "label": "0"},
        {"id": "2", "text": "world", "label": "1"},
    ]


def test_load_csv_rows_still_honors_its_limit(module, offline, url):
    rows = module.load_csv_rows(
        alias="demo", url=url, filename="rows.csv", limit=1
    )
    assert len(rows) == 1


def test_load_text_lines_still_works(module, offline, url):
    lines = module.load_text_lines(alias="demo", url=url, filename="rows.csv")
    assert lines == [
        "id,text,label",
        "1,hello,0",
        "2,world,1",
    ]


def test_load_json_payload_still_works(module, root, url):
    document = {"rows": [1, 2, 3]}
    response = FakeResponse(json.dumps(document).encode("utf-8"))
    with mock.patch.object(
        module, "_cache_root", return_value=root
    ), mock.patch.object(
        module.urllib_request, "urlopen", return_value=response
    ):
        assert module.load_json_payload(
            alias="demo", url=url, filename="rows.json"
        ) == document


def test_the_loaders_signatures_are_unchanged(module):
    for name in ("load_csv_rows", "load_json_payload", "load_text_lines"):
        parameters = inspect.signature(getattr(module, name)).parameters
        assert "alias" in parameters
        assert "url" in parameters
        assert "filename" in parameters


def test_a_returned_path_is_a_path(module, offline, url):
    from pathlib import Path

    path = module.cached_download(alias="demo", url=url, filename="rows.csv")
    assert isinstance(path, Path)


def test_the_new_helpers_are_importable_from_this_module(module):
    for name in ("download_cache_stats", "clear_download_cache"):
        assert callable(getattr(module, name, None)), f"§1 requires {name}"
