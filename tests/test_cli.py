"""`whenframe index`: a new library is built with whenframe's model; one built by an earlier version is refused."""

import contextlib
import json
import types

import pytest

from whenframe import cli
from whenframe.encoder import MODEL


def options(folder):
    """The indexing options of `whenframe index` and `whenframe watch`, as argparse gives them."""
    return types.SimpleNamespace(library=folder, fps=None, dedup=None, no_photos=False, speech=None, sounds=False)


def test_a_new_library_is_built_with_the_model(tmp_path):
    assert cli.open_library(options(tmp_path)).settings.model == MODEL


def test_a_library_of_an_earlier_version_asks_to_index_again(tmp_path, capsys):
    earlier = {"model": "siglip2-base+pe-core-b16", "fps": 1.0, "temporal": "temporal-siglip2-base"}
    (tmp_path / "config.json").write_text(json.dumps(earlier))
    with pytest.raises(SystemExit, match="index the videos again"):
        cli.open_library(options(tmp_path))
    assert cli.main(["--library", str(tmp_path), "search", "a dog jumps"]) == 1
    assert "index the videos again" in capsys.readouterr().err


def test_reading_a_library_never_built_does_not_build_it(tmp_path, capsys):
    folder = tmp_path / "none"
    for command in (["stats"], ["compact"], ["search", "a dog jumps"]):
        assert cli.main(["--library", str(folder), *command]) == 1
        assert not (folder / "config.json").exists()  # built later by `whenframe index`
    assert "no library in" in capsys.readouterr().err


def test_serve_builds_a_new_library_as_index_does(tmp_path, monkeypatch):
    served = []

    def make_server(lib, *args, **kwargs):  # a server that stops at once: only its library matters
        served.append(lib.settings)
        return contextlib.nullcontext(types.SimpleNamespace(serve_forever=lambda: None))

    monkeypatch.setattr(cli, "make_server", make_server)
    assert cli.main(["--library", str(tmp_path / "lib"), "serve"]) == 0
    assert served[-1].model == MODEL
