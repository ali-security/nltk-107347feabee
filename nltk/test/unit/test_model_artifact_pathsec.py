# Natural Language Toolkit: model-artifact APIs and the pathsec sandbox
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Regression tests for GHSA-8mgp-746c-j5xp (CVE-2026-81726, CWE-22/59/73).

Several model import/export APIs used the builtin ``open()`` on a
caller-controlled path, so with ``pathsec.ENFORCE`` on they still read and
wrote files outside the allowed NLTK data roots:

* ``TransitionParser.train`` (write) and ``TransitionParser.parse`` (read);
* ``AveragedPerceptron.save`` (write) and ``AveragedPerceptron.load`` (read);
* ``PerceptronTagger.save_to_json`` (write);
* ``save_maxent_params`` (write).

Each vector below is paired with a negative control that swaps the guarded
open back for the builtin one and shows the same input then really escapes,
so the refusal is proven to come from the fix and not from an unrelated error.
"""

import builtins
import json
import os

import pytest

import nltk.pathsec as pathsec

# sandbox / restricted_sandbox / pathsec_sandbox come from conftest.py.


def _gold_sent():
    from nltk.parse import DependencyGraph

    return DependencyGraph(
        """
Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""
    )


def _needs_sklearn():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")


def _plain_open(path, mode="r", *args, context=None, required_root=None, **kw):
    """The pre-fix sink: the builtin open, with pathsec's keywords dropped."""
    return builtins.open(path, mode, *args, **kw)


# --- TransitionParser ---------------------------------------------------------


def test_transition_parser_train_outside_root_is_refused(sandbox):
    _needs_sklearn()
    from nltk.parse.transitionparser import TransitionParser

    target = sandbox / "evil.model"
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    with pytest.raises(PermissionError):
        parser.train([_gold_sent()], str(target), verbose=False)
    assert not target.exists(), "the model was written outside the sandbox"


def test_transition_parser_train_negative_control(sandbox, monkeypatch):
    """With the builtin open restored the same call writes outside the root."""
    _needs_sklearn()
    import nltk.parse.transitionparser as tp

    monkeypatch.setattr(tp, "pathsec_open", _plain_open)
    target = sandbox / "evil.model"
    tp.TransitionParser(tp.TransitionParser.ARC_STANDARD).train(
        [_gold_sent()], str(target), verbose=False
    )
    assert target.exists()


def test_transition_parser_parse_outside_root_is_refused(sandbox, monkeypatch):
    from nltk.parse.transitionparser import TransitionParser

    planted = sandbox / "planted.model"
    planted.write_bytes(b"not a pickle")
    reached = []

    import nltk.parse.transitionparser as tp

    monkeypatch.setattr(
        tp, "allowlisted_pickle_load", lambda f, **kw: reached.append(f.read())
    )
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    with pytest.raises(PermissionError):
        parser.parse([_gold_sent()], str(planted))
    assert reached == [], "the outside model file was read"


def test_transition_parser_parse_negative_control(sandbox, monkeypatch):
    """With the builtin open restored the outside file is read and unpickled."""
    import nltk.parse.transitionparser as tp

    planted = sandbox / "planted.model"
    planted.write_bytes(b"OUTSIDE-BYTES")
    reached = []

    class _Stop(Exception):
        pass

    def _capture(f, **kw):
        reached.append(f.read())
        raise _Stop

    monkeypatch.setattr(tp, "pathsec_open", _plain_open)
    monkeypatch.setattr(tp, "allowlisted_pickle_load", _capture)
    with pytest.raises(_Stop):
        tp.TransitionParser(tp.TransitionParser.ARC_STANDARD).parse(
            [_gold_sent()], str(planted)
        )
    assert reached == [b"OUTSIDE-BYTES"]


def test_transition_parser_round_trip_inside_a_data_root(restricted_sandbox):
    """Over-block control: training and parsing with an in-root model works."""
    _needs_sklearn()
    from nltk.parse.transitionparser import TransitionParser

    model = os.path.join(restricted_sandbox, "tp.model")
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    parser.train([_gold_sent()], model, verbose=False)
    assert len(parser.parse([_gold_sent()], model)) == 1


# --- AveragedPerceptron.save / load -------------------------------------------


def test_averaged_perceptron_save_outside_root_is_refused(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    target = sandbox / "weights.json"
    with pytest.raises(PermissionError):
        AveragedPerceptron({"f": {"NN": 1.0}}).save(str(target))
    assert not target.exists()


def test_averaged_perceptron_load_outside_root_is_refused(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    planted = sandbox / "weights.json"
    planted.write_text('{"secret": {"NN": 1.0}}', encoding="utf-8")
    model = AveragedPerceptron()
    with pytest.raises(PermissionError):
        model.load(str(planted))
    assert model.weights == {}


def test_averaged_perceptron_negative_control(sandbox, monkeypatch):
    """With both guards removed the outside file is written and read back."""
    import nltk.tag.perceptron as perceptron

    monkeypatch.setattr(perceptron, "validate_tool_path", lambda *a, **k: None)
    monkeypatch.setattr(perceptron, "pathsec_open", _plain_open)
    target = sandbox / "weights.json"
    perceptron.AveragedPerceptron({"f": {"NN": 1.0}}).save(str(target))
    assert target.exists()
    model = perceptron.AveragedPerceptron()
    model.load(str(target))
    assert model.weights == {"f": {"NN": 1.0}}


@pytest.mark.skipif(os.name != "posix", reason="POSIX hardlinks")
def test_averaged_perceptron_save_through_in_root_hardlink_is_refused(
    pathsec_sandbox,
):
    """An in-root hardlink to an outside file must not be truncated/overwritten."""
    from nltk.tag.perceptron import AveragedPerceptron

    root, outside = pathsec_sandbox
    victim = outside / "victim.json"
    victim.write_text("ORIGINAL", encoding="utf-8")
    hard = root / "weights.json"
    try:
        os.link(str(victim), str(hard))
    except OSError:
        pytest.skip("hardlinks unavailable here")
    with pytest.raises(PermissionError):
        AveragedPerceptron({"f": {"NN": 1.0}}).save(str(hard))
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


def test_pathsec_open_does_not_truncate_a_hardlinked_target(pathsec_sandbox):
    """pathsec.open("w") defers O_TRUNC until the st_nlink check has passed, so a
    refused hardlinked destination is never zeroed first."""
    if os.name != "posix":
        pytest.skip("POSIX hardlinks")
    root, outside = pathsec_sandbox
    victim = outside / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    hard = root / "alias.txt"
    try:
        os.link(str(victim), str(hard))
    except OSError:
        pytest.skip("hardlinks unavailable here")
    with pytest.raises(PermissionError):
        pathsec.open(str(hard), "w")
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


# --- PerceptronTagger.save_to_json / load_from_json ---------------------------


def _tagger():
    from nltk.tag.perceptron import PerceptronTagger

    tagger = PerceptronTagger(load=False)
    tagger.model.weights = {"f": {"NN": 1.0}}
    tagger.tagdict = {"the": "DT"}
    tagger.classes = {"NN", "DT"}
    return tagger


def test_save_to_json_outside_root_is_refused(sandbox):
    loc = sandbox / "model_dir"
    with pytest.raises(PermissionError):
        _tagger().save_to_json(lang="eng", loc=str(loc))
    assert not loc.exists()


def test_train_save_loc_outside_root_is_refused(sandbox):
    from nltk.tag.perceptron import PerceptronTagger

    loc = sandbox / "model_dir"
    with pytest.raises(PermissionError):
        PerceptronTagger(load=False).train(
            [[("today", "NN"), ("is", "VBZ")]], save_loc=str(loc), nr_iter=1
        )
    assert not loc.exists()


def test_forced_save_dir_outside_root_is_refused(sandbox):
    """An assigned save_dir is not trusted: save_to_json still bounds it."""
    tagger = _tagger()
    tagger.save_dir = str(sandbox / "model_dir")
    with pytest.raises(PermissionError):
        tagger.save_to_json(lang="eng")
    assert not (sandbox / "model_dir").exists()


def test_save_to_json_negative_control(sandbox, monkeypatch):
    """Without the destination checks the model lands outside the sandbox."""
    import nltk.tag.perceptron as perceptron

    monkeypatch.setattr(perceptron, "validate_tool_dir", lambda *a, **k: None)
    monkeypatch.setattr(perceptron, "validate_path", lambda *a, **k: None)
    monkeypatch.setattr(pathsec, "validate_tool_dir", lambda *a, **k: None)
    monkeypatch.setattr(perceptron, "pathsec_open", _plain_open)
    loc = sandbox / "model_dir"
    _tagger().save_to_json(lang="eng", loc=str(loc))
    assert any(p.name.endswith(".weights.json") for p in loc.iterdir())


def test_load_from_json_outside_root_is_refused(sandbox):
    from nltk.tag.perceptron import PerceptronTagger

    planted = sandbox / "planted"
    planted.mkdir()
    for attr, payload in (
        ("weights", {"f": {"NN": 1.0}}),
        ("tagdict", {"f": "NN"}),
        ("classes", ["NN"]),
    ):
        (planted / f"averaged_perceptron_tagger_eng.{attr}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    for loc in (str(planted), planted):
        tagger = PerceptronTagger(load=False)
        with pytest.raises(PermissionError):
            tagger.load_from_json("eng", loc)
        assert tagger.tagdict == {}


def test_default_save_dir_round_trip(restricted_sandbox):
    """Over-block control: the default save_dir lives inside a data root, so a
    trained model saves and loads back without widening the sandbox."""
    from nltk.data import FileSystemPathPointer
    from nltk.tag.perceptron import PerceptronTagger

    tagger = _tagger()
    save_dir = tagger.save_dir
    assert tagger.save_dir == save_dir, "save_dir must be memoized"
    tagger.save_to_json(lang="eng")
    back = PerceptronTagger(load=False)
    back.load_from_json("eng", FileSystemPathPointer(save_dir))
    assert back.tagdict == {"the": "DT"}
    assert back.model.weights == {"f": {"NN": 1.0}}


# --- save_maxent_params -------------------------------------------------------


def test_save_maxent_params_outside_root_is_refused(sandbox):
    numpy = pytest.importorskip("numpy")
    from nltk.classify.maxent import save_maxent_params

    with pytest.raises(PermissionError):
        save_maxent_params(numpy.array([0.1]), {}, [], {}, tab_dir=str(sandbox))
    assert sorted(p.name for p in sandbox.iterdir()) == []


def test_save_maxent_params_negative_control(sandbox, monkeypatch):
    numpy = pytest.importorskip("numpy")
    import nltk.classify.maxent as maxent

    monkeypatch.setattr(maxent, "validate_path", lambda *a, **k: None)
    monkeypatch.setattr(maxent, "pathsec_open", _plain_open)
    maxent.save_maxent_params(numpy.array([0.1]), {}, [], {}, tab_dir=str(sandbox))
    assert (sandbox / "weights.txt").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks")
def test_save_maxent_params_symlinked_out_of_the_root_is_refused(pathsec_sandbox):
    numpy = pytest.importorskip("numpy")
    from nltk.classify.maxent import save_maxent_params

    root, outside = pathsec_sandbox
    link = root / "tabs"
    os.symlink(str(outside), str(link))
    with pytest.raises(PermissionError):
        save_maxent_params(numpy.array([0.1]), {}, [], {}, tab_dir=str(link))
    assert not list(outside.iterdir())


# --- pathsec.validate_path: the URL-scheme bypass -----------------------------


@pytest.mark.parametrize(
    "evil",
    [
        "http://../../../../etc/passwd",
        "HTTP://../../etc/passwd",
        "  ftp://../../etc/passwd",
        "file://evil",
        "file:///etc/passwd?x=1",
    ],
)
def test_url_shaped_model_paths_are_refused(sandbox, evil):
    """A URL scheme used to wave any string through validate_path, and to the
    kernel ``http://..`` is a directory ``http:`` followed by ``..``."""
    from nltk.tag.perceptron import AveragedPerceptron

    with pytest.raises((PermissionError, ValueError)):
        pathsec.validate_path(evil, context="test")
    with pytest.raises((PermissionError, ValueError)):
        AveragedPerceptron().save(evil)
