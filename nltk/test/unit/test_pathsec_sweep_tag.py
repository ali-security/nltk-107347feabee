# Natural Language Toolkit: pathsec sweep tests (nltk.tag sinks)
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT
#
"""Attack tests for the caller-controlled model-path sinks hardened under
GHSA-8mgp-746c-j5xp in :mod:`nltk.tag`.

The taggers here hand a model path to a native extension or an external
process that ``pathsec.open`` cannot wrap:

* ``CRFTagger.set_model_file`` / ``CRFTagger.train`` -> pycrfsuite C-extension
  (``Tagger.open`` / ``Trainer.train``).
* ``StanfordTagger.tag_sents`` -> a Java subprocess (``-model`` /
  ``-loadClassifier``).
* ``HunposTagger.__init__`` -> the ``hunpos-tag`` subprocess argv.

Each patched API now bounds the path immediately before the hand-off, so a
model path *outside* the NLTK data sandbox is refused. The outside target is a
fresh directory under the real home directory; never a temp dir, because the
system temp dir can itself be an allowed root (and on Linux
``tempfile.mkdtemp()`` lives under the shared ``/tmp``).
"""

import inspect
import os
import re
import socket
from pathlib import Path

import pytest

import nltk.pathsec as pathsec

# The pathsec sandbox fixtures (sandbox / restricted_sandbox / pathsec_sandbox)
# are provided by nltk/test/unit/conftest.py.

_POSIX = os.name == "posix"


class _ReachedSink(Exception):
    """Raised in place of the real sink so a test can see what it was handed."""


def test_negative_control_pathsec_open_refuses_outside(sandbox):
    """Baseline: pathsec.open() itself refuses a write outside the sandbox."""
    target = sandbox / "pwned.txt"
    with pytest.raises(PermissionError):
        pathsec.open(str(target), "w")
    assert not target.exists()


def test_crf_set_model_file_refuses_outside_path(sandbox):
    """CRFTagger.set_model_file() must refuse an outside model path before the
    pycrfsuite native loader touches it.

    Reached without pycrfsuite installed: the guard runs before
    ``self._tagger.open``, so ``object.__new__`` (no ``__init__``, which needs
    pycrfsuite) suffices to drive the sink.
    """
    from nltk.tag.crf import CRFTagger

    target = sandbox / "model.crf.tagger"
    target.write_text("stub", encoding="utf-8")
    ct = object.__new__(CRFTagger)
    with pytest.raises(PermissionError):
        ct.set_model_file(str(target))


def test_crf_train_refuses_outside_path(sandbox):
    """CRFTagger.train() must refuse an outside destination before the pycrfsuite
    Trainer writes the model."""
    pytest.importorskip("pycrfsuite")
    from nltk.tag.crf import CRFTagger

    target = sandbox / "trained.crf.tagger"
    ct = CRFTagger()
    with pytest.raises(PermissionError):
        ct.train([[("dog", "Noun"), ("runs", "Verb")]], str(target))
    assert not target.exists()


def _stanford_tagger(path):
    from nltk.tag.stanford import StanfordPOSTagger

    tagger = object.__new__(StanfordPOSTagger)
    tagger._stanford_model = path
    tagger._stanford_jar = "unused.jar"
    tagger._encoding = "utf8"
    tagger.java_options = "-mx1000m"
    return tagger


def test_stanford_tag_sents_refuses_outside_model(sandbox, monkeypatch):
    """StanfordTagger.tag_sents() must refuse an outside model path before the
    JVM subprocess is spawned. ``java`` is replaced so no JVM is ever started."""
    import nltk.tag.stanford as stanford_module

    def _boom(cmd, *args, **kwargs):
        raise _ReachedSink(list(cmd))

    monkeypatch.setattr(stanford_module, "java", _boom)
    target = sandbox / "english-bidirectional-distsim.tagger"
    target.write_text("stub", encoding="utf-8")
    tagger = _stanford_tagger(str(target))
    with pytest.raises(PermissionError):
        tagger.tag_sents([["What", "is", "the", "airspeed"]])


def _drive_hunpos_init(path, monkeypatch):
    """Drive HunposTagger.__init__ with find_file/find_binary stubbed out, so the
    guard is the only thing between the caller's string and the subprocess argv.
    ``Popen`` is replaced so nothing is ever spawned."""
    import nltk.tag.hunpos as hunpos_module

    def _boom(cmd, *args, **kwargs):
        raise _ReachedSink(list(cmd))

    monkeypatch.setattr(hunpos_module, "find_file", lambda p, **kw: p)
    monkeypatch.setattr(hunpos_module, "find_binary", lambda *a, **kw: "hunpos-tag")
    monkeypatch.setattr(hunpos_module, "Popen", _boom)
    hunpos_module.HunposTagger(path)


def test_hunpos_init_refuses_outside_model(sandbox, monkeypatch):
    """HunposTagger.__init__() must refuse an outside model path before the
    hunpos-tag subprocess is spawned."""
    model = sandbox / "en_wsj.model"
    model.write_text("stub", encoding="utf-8")
    with pytest.raises(PermissionError):
        _drive_hunpos_init(str(model), monkeypatch)


def test_hunpos_in_root_model_reaches_argv_verbatim(restricted_sandbox, monkeypatch):
    """Over-block control: an in-root model is handed to the subprocess as the
    exact string that was validated."""
    model = os.path.join(restricted_sandbox, "en_wsj.model")
    with open(model, "w", encoding="utf-8") as handle:
        handle.write("stub")
    with pytest.raises(_ReachedSink) as reached:
        _drive_hunpos_init(model, monkeypatch)
    assert reached.value.args[0] == ["hunpos-tag", model]


def test_tagger_sources_route_through_pathsec():
    """Grep-style guard: the patched sinks must reference the pathsec sentinel,
    so a future refactor that drops the check is caught here."""
    from nltk.chunk import named_entity
    from nltk.tag import crf, hunpos, perceptron, stanford

    crf_set_src = inspect.getsource(crf.CRFTagger.set_model_file)
    assert (
        'validate_tool_path(model_file, context="CRFTagger.set_model_file")'
        in crf_set_src
    )

    crf_train_src = inspect.getsource(crf.CRFTagger.train)
    assert 'validate_tool_path(model_file, context="CRFTagger.train"' in crf_train_src

    stanford_src = inspect.getsource(stanford.StanfordTagger.tag_sents)
    assert "validate_tool_path(" in stanford_src
    assert "self._stanford_model" in stanford_src

    stanford_init_src = inspect.getsource(stanford.StanfordTagger.__init__)
    assert "validate_tool_path(self._stanford_model" in stanford_init_src

    hunpos_src = inspect.getsource(hunpos.HunposTagger.__init__)
    assert "validate_tool_path(self._hunpos_model" in hunpos_src

    save_src = inspect.getsource(perceptron.PerceptronTagger.save_to_json)
    assert "validate_tool_dir(loc" in save_src
    assert "_validate_name_component(lang" in save_src

    ne_src = inspect.getsource(named_entity.Maxent_NE_Chunker.save_params)
    assert "validate_path(tab_dir" in ne_src


def test_perceptron_module_has_no_bare_open():
    """There is no builtin ``open(`` left in perceptron.py: model reads/writes go
    through ``pathsec_open`` or a pinned ``os.open`` descriptor."""
    import nltk.tag.perceptron as perceptron

    source = inspect.getsource(perceptron)
    bare = [
        line.strip()
        for line in source.splitlines()
        if re.search(r"(?<![\w.])open\(", line)
        and "pathsec_open" not in line
        and "os.open" not in line
        and not line.strip().startswith("#")
    ]
    assert bare == [], f"unexpected bare open(): {bare}"


# --- the escape matrix, fired at every guarded model-path sink ---------------
_NEEDS_POSIX = {"symlink-final", "symlink-intermediate-dir", "hardlink-to-outside"}


def _vector(name, root, outside):
    """Materialise escape vector *name* and return its path value."""
    if name in _NEEDS_POSIX and not _POSIX:
        pytest.skip(f"{name} is a POSIX-only filesystem shape")
    secret = outside / "secret"
    if not secret.exists():
        secret.write_text("SECRET", encoding="utf-8")
    if name == "plain-outside":
        return str(outside / "m.model")
    if name == "outside-nested":
        return str(outside / "deep" / "er" / "m.model")
    if name == "outside-existing":
        return str(secret)
    if name == "traversal-dotdot":
        return os.path.join(str(root), "..", "..", "..", "etc", "passwd")
    if name == "symlink-final":
        link = root / "link.model"
        if not link.is_symlink():
            os.symlink(str(secret), str(link))
        return str(link)
    if name == "symlink-intermediate-dir":
        linkdir = root / "linkdir"
        if not linkdir.is_symlink():
            os.symlink(str(outside), str(linkdir))
        return str(linkdir / "secret")
    if name == "hardlink-to-outside":
        hard = root / "hard.model"
        if not hard.exists():
            try:
                os.link(str(secret), str(hard))
            except OSError:
                pytest.skip("hardlinks unavailable here")
        return str(hard)
    if name == "nul-trailing":
        return str(outside / "m.model") + "\x00.model"
    if name == "bytes-outside":
        return str(outside / "m.model").encode()
    if name == "pathlib-outside":
        return Path(str(outside / "m.model"))
    raise AssertionError(f"unknown vector {name!r}")


def _drive_crf_set(path, monkeypatch):
    from nltk.tag.crf import CRFTagger

    object.__new__(CRFTagger).set_model_file(path)


def _drive_crf_train(path, monkeypatch):
    pytest.importorskip("pycrfsuite")
    from nltk.tag.crf import CRFTagger

    CRFTagger().train([[("dog", "N"), ("runs", "V")]], path)


def _drive_stanford_tag_sents(path, monkeypatch):
    import nltk.tag.stanford as stanford_module

    def _boom(cmd, *args, **kwargs):
        raise _ReachedSink(list(cmd))

    monkeypatch.setattr(stanford_module, "java", _boom)
    _stanford_tagger(path).tag_sents([["What", "is", "the", "airspeed"]])


def _drive_perceptron_save(path, monkeypatch):
    from nltk.tag.perceptron import AveragedPerceptron

    AveragedPerceptron().save(path)


def _drive_perceptron_load(path, monkeypatch):
    from nltk.tag.perceptron import AveragedPerceptron

    AveragedPerceptron().load(path)


def _tagger():
    from nltk.tag.perceptron import PerceptronTagger

    tagger = PerceptronTagger(load=False)
    tagger.model.weights = {"f": {"NN": 1.0}}
    tagger.tagdict = {"the": "DT"}
    tagger.classes = {"NN", "DT"}
    return tagger


def _drive_save_to_json(path, monkeypatch):
    _tagger().save_to_json(lang="eng", loc=path)


def _drive_train_save_loc(path, monkeypatch):
    from nltk.tag.perceptron import PerceptronTagger

    PerceptronTagger(load=False).train(
        [[("today", "NN"), ("is", "VBZ")]], save_loc=path, nr_iter=1
    )


def _drive_load_from_json(path, monkeypatch):
    from nltk.tag.perceptron import PerceptronTagger

    PerceptronTagger(load=False).load_from_json("eng", path)


def _drive_perceptron_init(path, monkeypatch):
    from nltk.tag.perceptron import PerceptronTagger

    PerceptronTagger(load=True, lang="eng", loc=path)


def _drive_ne_save_params(path, monkeypatch):
    from nltk.chunk.named_entity import Maxent_NE_Chunker

    chunker = object.__new__(Maxent_NE_Chunker)
    chunker._save_dir = None
    Maxent_NE_Chunker.save_params(chunker, path)


# Sinks that take a *file* path handed straight to a native loader or argv.
_FILE_SINKS = {
    "CRFTagger.set_model_file": _drive_crf_set,
    "CRFTagger.train": _drive_crf_train,
    "StanfordTagger.tag_sents": _drive_stanford_tag_sents,
    "HunposTagger.__init__": _drive_hunpos_init,
    "AveragedPerceptron.save": _drive_perceptron_save,
    "AveragedPerceptron.load": _drive_perceptron_load,
}

# Sinks that take a *directory* to write model artifacts into / read them from.
_DIR_SINKS = {
    "PerceptronTagger.save_to_json": _drive_save_to_json,
    "PerceptronTagger.train(save_loc)": _drive_train_save_loc,
    "PerceptronTagger.load_from_json": _drive_load_from_json,
    "PerceptronTagger(load=True, loc=)": _drive_perceptron_init,
    "Maxent_NE_Chunker.save_params": _drive_ne_save_params,
}

_FILE_ESCAPES = [
    "plain-outside",
    "outside-nested",
    "outside-existing",
    "traversal-dotdot",
    "symlink-final",
    "symlink-intermediate-dir",
    "hardlink-to-outside",
    "nul-trailing",
    "bytes-outside",
    "pathlib-outside",
]

# A directory destination legitimately need not exist yet, and a hardlink is a
# file-shaped vector, so it does not apply to the directory sinks.
_DIR_ESCAPES = [v for v in _FILE_ESCAPES if v != "hardlink-to-outside"]


@pytest.mark.parametrize("sink", sorted(_FILE_SINKS))
@pytest.mark.parametrize("vector", _FILE_ESCAPES)
def test_file_sinks_refuse_every_escape_vector(
    pathsec_sandbox, monkeypatch, sink, vector
):
    """No model-*file* sink may accept any escape form."""
    root, outside = pathsec_sandbox
    path = _vector(vector, root, outside)
    with pytest.raises((PermissionError, ValueError)):
        _FILE_SINKS[sink](path, monkeypatch)
    # nothing was written outside the sandbox
    assert sorted(p.name for p in outside.iterdir()) == ["secret"]
    assert (outside / "secret").read_text(encoding="utf-8") == "SECRET"


@pytest.mark.parametrize("sink", sorted(_DIR_SINKS))
@pytest.mark.parametrize("vector", _DIR_ESCAPES)
def test_dir_sinks_refuse_every_escape_vector(
    pathsec_sandbox, monkeypatch, sink, vector
):
    """No model-*directory* sink may accept any escape form."""
    root, outside = pathsec_sandbox
    path = _vector(vector, root, outside)
    with pytest.raises((PermissionError, ValueError, LookupError)):
        _DIR_SINKS[sink](path, monkeypatch)
    assert sorted(p.name for p in outside.iterdir()) == ["secret"]


def test_averaged_perceptron_round_trip_inside_the_root(restricted_sandbox):
    """Over-block control: a model saved inside a data root reloads unchanged."""
    from nltk.tag.perceptron import AveragedPerceptron

    target = os.path.join(restricted_sandbox, "weights.json")
    model = AveragedPerceptron({"f": {"NN": 1.0}})
    model.save(target)
    reloaded = AveragedPerceptron()
    reloaded.load(target)
    assert reloaded.weights == {"f": {"NN": 1.0}}


# --- pathsec.validate_tool_path unit-level behaviour --------------------------
def test_validate_tool_path_rejects_option_shaped_paths(restricted_sandbox):
    """A path that begins with '-' becomes an option, not a filename (CWE-88)."""
    for bad in ("-mx4g", "--loadClassifier", "-"):
        with pytest.raises(PermissionError):
            pathsec.validate_tool_path(bad, context="probe")


def test_validate_tool_path_rejects_blank_and_nul(restricted_sandbox):
    for bad in ("", "   ", "\t", "\n", "a\x00b", "\x00"):
        with pytest.raises(PermissionError):
            pathsec.validate_tool_path(bad, context="probe")


def test_validate_tool_path_write_destination_may_not_exist(restricted_sandbox):
    """must_exist=False is for a file the tool will create, so a missing path is
    fine, but it still has to be inside the sandbox."""
    inside = os.path.join(restricted_sandbox, "not_yet.model")
    pathsec.validate_tool_path(inside, context="probe", must_exist=False)
    with pytest.raises(FileNotFoundError):
        pathsec.validate_tool_path(inside, context="probe")
    # and an existing regular file is accepted either way
    with pathsec.open(inside, "w", context="probe") as handle:
        handle.write("{}")
    pathsec.validate_tool_path(inside, context="probe")


@pytest.mark.skipif(not _POSIX, reason="POSIX file types")
def test_validate_tool_path_rejects_non_regular_files(restricted_sandbox):
    """A FIFO/socket/directory inside the root passes containment but would hang
    or confuse a native loader, so the file-type check refuses it."""
    root = Path(restricted_sandbox)
    fifo = root / "f.model"
    os.mkfifo(str(fifo))
    adir = root / "d.model"
    adir.mkdir()
    bad_paths = [fifo, adir]
    sk = None
    sockpath = root / "s.model"
    try:
        sk = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sk.bind(str(sockpath))
        bad_paths.append(sockpath)
    except OSError:  # pragma: no cover - AF_UNIX path too long on some hosts
        pass
    try:
        for bad in bad_paths:
            # containment alone says yes; the tool-path guard says no
            pathsec.validate_path(str(bad), context="probe")
            with pytest.raises(PermissionError):
                pathsec.validate_tool_path(str(bad), context="probe")
    finally:
        if sk is not None:
            sk.close()


def test_validate_path_no_longer_waves_through_a_blank_path(restricted_sandbox):
    """Regression: ``validate_path`` used to return early for any all-whitespace
    string, so ``"   "`` silently became a file in the CWD, escaping the sandbox
    at every call site that trusts validate_path alone."""
    for blank in ("   ", "\t", "\n", " \t "):
        with pytest.raises(PermissionError):
            pathsec.validate_path(blank, context="probe")
    # the genuinely empty path stays a no-op: nothing can open it
    pathsec.validate_path("", context="probe")
    pathsec.validate_path(None, context="probe")


# --- sandbox-widening: the escape that would defeat every guard above --------
def test_sandbox_widening_primitive_is_gone():
    """The helper that appended a caller directory to nltk.data.path must not come
    back: it let one public call disarm validate_path for the whole process."""
    import nltk.tag.perceptron as perceptron

    assert not hasattr(perceptron, "_authorize_private_dir")
    source = inspect.getsource(perceptron)
    assert "nltk.data.path.append" not in source
    assert "_ALLOWED_ROOTS_CACHE" not in source


def test_model_dir_authorization_does_not_widen_the_sandbox(sandbox):
    """Loading a model from a caller-supplied (private, user-owned) directory
    must not add that directory to the allowed roots."""
    import nltk.data
    from nltk.tag.perceptron import PerceptronTagger

    os.chmod(sandbox, 0o700)
    with pytest.raises((PermissionError, ValueError, OSError)):
        PerceptronTagger(load=True, lang="eng", loc=str(sandbox))
    real = os.path.realpath(str(sandbox))
    authorized = [
        os.path.realpath(str(p)) for p in nltk.data.path if isinstance(p, str)
    ]
    assert real not in authorized
    with pytest.raises(PermissionError):
        pathsec.validate_path(os.path.join(real, "anything"), context="probe")


def test_trained_model_dir_is_allocated_inside_a_data_root(restricted_sandbox):
    """NLTK's own trained-model dir is allocated inside a data root, so saving
    and loading need no sandbox widening at all."""
    from nltk.tag.perceptron import PerceptronTagger

    save_dir = PerceptronTagger(load=False).save_dir
    real = os.path.realpath(save_dir)
    root = os.path.realpath(restricted_sandbox)
    assert real.startswith(root + os.sep), f"{save_dir} is outside {root}"
    pathsec.validate_path(save_dir, context="probe")
    if _POSIX:
        assert (os.stat(real).st_mode & 0o077) == 0, "staging dir is not private"


# --- the OTHER caller-controlled component: lang becomes a filename -----------
_LANG_ESCAPES = [
    "sub/../../../../../../../../etc",
    "..",
    ".",
    "",
    "   ",
    "a/b",
    "a\\b",
    "/etc/passwd",
    "x\x00",
]


@pytest.mark.parametrize("lang", _LANG_ESCAPES)
def test_save_to_json_refuses_a_path_shaped_lang(pathsec_sandbox, lang):
    """``lang`` is interpolated into the model filename, which is opened relative
    to a pinned directory fd. The fd anchors the base but NOT a ``..`` inside the
    name, so a path-shaped lang wrote outside the sandbox entirely (CWE-22)."""
    root, outside = pathsec_sandbox
    loc = root / "mdir"
    loc.mkdir(mode=0o700)
    (loc / "averaged_perceptron_tagger_sub").mkdir(mode=0o700)
    with pytest.raises((ValueError, PermissionError)):
        _tagger().save_to_json(lang=lang, loc=str(loc))
    assert not list(outside.iterdir()), "a path-shaped lang escaped the sandbox"


@pytest.mark.parametrize("lang", ["eng", "xxx", "sv", "rus", "en-GB", "zh_TW", "a.b"])
def test_ordinary_language_codes_still_work(pathsec_sandbox, lang):
    """Over-block control: a real language code is a plain filename component."""
    from nltk.tag.perceptron import PerceptronTagger

    root, _ = pathsec_sandbox
    loc = root / "mdir"
    _tagger().save_to_json(lang=lang, loc=str(loc))
    written = sorted(p.name for p in loc.iterdir())
    assert written == [
        f"averaged_perceptron_tagger_{lang}.classes.json",
        f"averaged_perceptron_tagger_{lang}.tagdict.json",
        f"averaged_perceptron_tagger_{lang}.weights.json",
    ]
    reloaded = PerceptronTagger(load=False)
    reloaded.load_from_json(lang, str(loc))
    assert reloaded.classes == {"NN", "DT"}


def test_param_files_is_the_lang_chokepoint():
    """Both the save and the load side build filenames here, so the check lives
    in one place rather than being duplicated (and forgotten) at each caller."""
    from nltk.tag.perceptron import PerceptronTagger

    tagger = PerceptronTagger(load=False)
    with pytest.raises(ValueError):
        list(tagger.param_files("../evil"))
    assert list(tagger.param_files("eng")) == [
        "averaged_perceptron_tagger_eng.weights.json",
        "averaged_perceptron_tagger_eng.tagdict.json",
        "averaged_perceptron_tagger_eng.classes.json",
    ]


# --- the staging-dir allocator: a prefix is concatenated, never resolved ------
_PREFIX_ESCAPES = ["../../evil_", "sub/../../evil_", "a\x00b", "a\\b", "/abs_", "a/b_"]


@pytest.mark.parametrize("prefix", _PREFIX_ESCAPES)
def test_make_staging_dir_refuses_a_path_shaped_prefix(restricted_sandbox, prefix):
    """``tempfile.mkdtemp`` concatenates *prefix* onto *dir*, so a ``..`` inside
    it places the staging directory outside the validated data root (CWE-22)."""
    import nltk.data

    with pytest.raises(ValueError):
        nltk.data.make_staging_dir(prefix=prefix)


def test_make_staging_dir_still_stages_inside_the_root(restricted_sandbox):
    """Over-block control: an ordinary prefix still allocates inside the root,
    private and unpredictably named."""
    import nltk.data

    staged = nltk.data.make_staging_dir(prefix="nltk_probe_")
    real = os.path.realpath(staged)
    assert real.startswith(os.path.realpath(restricted_sandbox) + os.sep)
    assert os.path.basename(real).startswith("nltk_probe_")
    if _POSIX:
        assert (os.stat(real).st_mode & 0o077) == 0


def test_tagger_save_dir_refuses_a_path_shaped_lang(pathsec_sandbox):
    """The tagger reaches the allocator through ``save_dir``; a path-shaped lang
    must not stage output outside the sandbox."""
    from nltk.tag.perceptron import PerceptronTagger

    root, outside = pathsec_sandbox
    seed = root / "nltk_averaged_perceptron_tagger_x"
    seed.mkdir()
    rel = os.path.relpath(os.path.realpath(str(outside)), os.path.realpath(str(seed)))
    with pytest.raises(ValueError):
        PerceptronTagger(load=False, lang="x/" + rel + "/evil").save_dir
    assert not list(outside.iterdir()), "save_dir staged output outside the sandbox"


# --- PathPointer objects: the branch that assumes the caller already resolved --
def test_filesystem_pointer_to_an_outside_dir_is_refused(pathsec_sandbox):
    """A FileSystemPathPointer is a str subclass, so it takes the absolute-path
    branch and must meet the same guard as a plain string."""
    import json

    from nltk.data import FileSystemPathPointer
    from nltk.tag.perceptron import PerceptronTagger

    root, outside = pathsec_sandbox
    planted = outside / "plantdir"
    planted.mkdir()
    for attr, payload in (
        ("weights", {"f": {"NN": 1.0}}),
        ("tagdict", {"f": "NN"}),
        ("classes", ["NN"]),
    ):
        (planted / f"averaged_perceptron_tagger_eng.{attr}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    tagger = PerceptronTagger(load=False)
    with pytest.raises(PermissionError):
        tagger.load_from_json("eng", FileSystemPathPointer(str(planted)))
    assert tagger.tagdict == {}


@pytest.mark.skipif(not _POSIX, reason="POSIX symlinks")
def test_in_root_symlink_is_refused_by_design(restricted_sandbox):
    """A final-component symlink is refused even when its target is inside the
    root, matching what ``pathsec.open`` already does for descriptors it owns."""
    root = Path(restricted_sandbox)
    real = root / "real.model"
    real.write_text("{}", encoding="utf-8")
    link = root / "link.model"
    os.symlink(str(real), str(link))

    pathsec.validate_tool_path(str(real), context="probe")
    pathsec.validate_path(str(link), context="probe")
    with pytest.raises(PermissionError):
        pathsec.validate_tool_path(str(link), context="probe")


def test_tool_path_string_checks_apply_even_with_enforce_off(
    restricted_sandbox, monkeypatch
):
    """``ENFORCE = False`` relaxes *sandbox policy*; it does not make ``-mx4g``
    or a NUL byte a valid model filename, so those checks stay on."""
    monkeypatch.setattr(pathsec, "ENFORCE", False)
    for bad in ("-mx4g", "a\x00b", "   "):
        with pytest.raises(PermissionError):
            pathsec.validate_tool_path(bad, context="probe")


def test_integer_descriptor_is_a_documented_pass_through(pathsec_sandbox):
    """``pathsec.open`` passes an ``int`` straight to ``builtins.open``: to hand
    NLTK a descriptor the caller must already have opened the file, so this
    grants no access they did not have."""
    from nltk.tag.perceptron import AveragedPerceptron

    root, outside = pathsec_sandbox
    secret = outside / "secret.json"
    secret.write_text('{"s": {"NN": 1.0}}', encoding="utf-8")
    fd = os.open(str(secret), os.O_RDONLY)
    model = AveragedPerceptron()
    model.load(fd)
    assert model.weights == {"s": {"NN": 1.0}}
