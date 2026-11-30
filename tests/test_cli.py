"""`whenframe index --model`: the model a new library is built with, kept for the library."""

import types

import pytest

from whenframe import cli, temporal
from whenframe.encoder import DEFAULT_LIBRARY, LARGE_LIBRARY, SMALL_LIBRARY


def options(folder, model=None, no_temporal=False):
    """The indexing options of `whenframe index` and `whenframe watch`, as argparse gives them."""
    return types.SimpleNamespace(library=folder, fps=None, dedup=None, no_photos=False, no_temporal=no_temporal,
                                 model=model, backend=None, speech=None, sounds=False)  # fmt: skip


def test_a_new_library_is_built_with_the_model_asked_for(tmp_path):
    asked = ((None, DEFAULT_LIBRARY), ("standard", DEFAULT_LIBRARY), ("large", LARGE_LIBRARY), ("small", SMALL_LIBRARY))
    for model, built in asked:
        settings = cli.open_library(options(tmp_path / str(model), model)).settings
        assert settings.model == built
        assert settings.temporal == temporal.for_library(built) != ""  # through whenframe's models
    plain = cli.open_library(options(tmp_path / "plain", "large", no_temporal=True)).settings
    assert (plain.model, plain.temporal) == (LARGE_LIBRARY, "")


def test_a_library_keeps_the_model_it_was_built_with(tmp_path):
    cli.open_library(options(tmp_path, "large"))
    assert cli.open_library(options(tmp_path)).settings.model == LARGE_LIBRARY  # --model left out
    assert cli.open_library(options(tmp_path, "large")).settings.model == LARGE_LIBRARY
    with pytest.raises(SystemExit, match="needs a library of its own"):
        cli.open_library(options(tmp_path, "standard"))


def test_reading_a_library_never_built_does_not_build_it(tmp_path, capsys):
    folder = tmp_path / "none"
    for command in (["stats"], ["compact"], ["search", "a dog jumps"]):
        assert cli.main(["--library", str(folder), *command]) == 1
        assert not (folder / "config.json").exists()  # built later by `whenframe index`, with whenframe's models
    assert "no library in" in capsys.readouterr().err


def test_serve_builds_a_new_library_as_index_does(tmp_path, monkeypatch):
    from whenframe import server

    served = []
    monkeypatch.setattr(server, "serve", lambda lib, *args, **kwargs: served.append(lib.settings))
    for folder, asked, built in (("standard", [], DEFAULT_LIBRARY), ("large", ["--model", "large"], LARGE_LIBRARY),
                                 ("small", ["--model", "small"], SMALL_LIBRARY)):  # fmt: skip
        assert cli.main(["--library", str(tmp_path / folder), "serve", *asked]) == 0
        assert (served[-1].model, served[-1].temporal) == (built, temporal.for_library(built))
    assert served[0].temporal != ""  # the container's `serve --watch /videos` builds its library through them
