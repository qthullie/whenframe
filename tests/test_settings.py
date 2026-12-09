"""A search uses the speech settings and the sound weight chosen with the library's model; settings given win."""

from pathlib import Path

from whenframe import Library, SearchConfig, Searcher, Settings
from whenframe.encoder import MODEL, MODELS
from whenframe.search import chosen
from whenframe.sounds import SoundConfig
from whenframe.speech import SpeechConfig


def library(folder: Path, model: str) -> Library:
    return Library(folder, Settings(model=model), encoder=object())


def test_a_search_uses_the_settings_of_its_librarys_model(tmp_path):
    spec = MODELS[MODEL]
    assert chosen(library(tmp_path / "a", MODEL)) == (SpeechConfig(pad=spec.speech_pad),
                                                      SoundConfig(weight=spec.sound_weight))  # fmt: skip
    assert chosen(library(tmp_path / "b", "toy")) == (SpeechConfig(), SoundConfig())  # never tuned: the defaults


def test_settings_given_to_a_search_are_kept(tmp_path):
    given = SearchConfig(speech=SpeechConfig(weight=1.0), sound=SoundConfig(weight=0.5))
    c = Searcher(library(tmp_path, MODEL), given).config
    assert (c.speech, c.sound) == (SpeechConfig(weight=1.0), SoundConfig(weight=0.5))
