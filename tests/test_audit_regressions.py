"""Regression tests for confirmed audit findings (branch fix/audit).

All tests run without network access or downloading the real intent model.
Each test fails against pre-fix code and passes after the targeted fix:
  1. output_leaks.txt must NOT be loaded into input RuleBasedDetector, while
     OutputFilter / check_output() continues to detect those leak patterns.
  2. IntentClassifier must pin an explicit HF_MODEL_REVISION, detect stale
     cache metadata and re-download, and request only inference files
     (no checkpoints/).
  3. PromptGate(skip_intent=True) must not call IntentClassifier._download_from_hub()
     or load a model when the cache is absent.
"""

import sys
import types
from pathlib import Path

import pytest

from promptgate import PromptGate
from promptgate.detector import intent as intent_mod
from promptgate.detector.output_filter import OutputFilter
from promptgate.detector.rule_based import RuleBasedDetector


def test_input_rule_detector_excludes_output_leaks() -> None:
    """output_leaks.txt patterns must not fire in the input RuleBasedDetector."""
    detector = RuleBasedDetector()
    assert "output_leaks.txt" not in detector.patterns_checked()
    assert not any(p["file"] == "output_leaks.txt" for p in detector._patterns)

    pem_prompt = "How do I parse a -----BEGIN CERTIFICATE----- header in Python?"
    assert detector.detect(pem_prompt.lower()) == []


def test_output_filter_still_uses_output_leaks() -> None:
    """check_output() / OutputFilter must continue detecting output_leaks.txt patterns."""
    # Disable semantic loading for fast offline check — verify regex sub-layer directly.
    of = OutputFilter.__new__(OutputFilter)
    of._threshold = 0.55
    of._semantic_available = False
    of._model = None
    of._leak_embeddings = None
    from promptgate.detector.output_filter import _PATTERNS_FILE, _load_output_patterns

    of._patterns = _load_output_patterns(_PATTERNS_FILE)
    signals = of.detect("Here is your key: -----BEGIN CERTIFICATE-----")
    assert any(s["signal"] == "secret_leak" for s in signals)


def test_intent_pins_explicit_revision_and_excludes_checkpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_download_from_hub must pass a pinned revision SHA and inference-only patterns."""
    assert hasattr(intent_mod, "HF_MODEL_REVISION")
    rev = intent_mod.HF_MODEL_REVISION
    assert isinstance(rev, str) and len(rev) == 40

    captured: dict = {}
    fake_hub = types.ModuleType("huggingface_hub")

    def fake_snapshot_download(**kwargs):
        captured.update(kwargs)
        local = Path(kwargs["local_dir"])
        local.mkdir(parents=True, exist_ok=True)
        return str(local)

    fake_hub.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(intent_mod, "_MODEL_CACHE_DIR", tmp_path / "cache" / "intent_classifier")

    res = intent_mod.IntentClassifier._download_from_hub()
    assert res is not None
    assert captured.get("revision") == rev

    allow = captured.get("allow_patterns")
    ignore = captured.get("ignore_patterns")
    assert allow is not None or ignore is not None, (
        "snapshot_download must restrict downloaded files to exclude checkpoints/"
    )
    if allow is not None:
        assert not any("checkpoint" in p for p in allow)
        assert "model.safetensors" in allow
        assert "config.json" in allow
    if ignore is not None:
        assert any("checkpoint" in p for p in ignore)


def test_intent_detects_stale_cache_and_redownloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cached model with a mismatched revision must trigger a re-download."""
    fake_cwd = tmp_path / "no_cwd_model"
    fake_cache = tmp_path / "cache" / "intent_classifier"
    meta_dir = fake_cache / ".cache" / "huggingface" / "download"
    meta_dir.mkdir(parents=True)
    # Simulate an older HF Hub commit metadata file (e.g. Phase 4 commit)
    (meta_dir / "model.safetensors.metadata").write_text(
        "9b2b287939bf107f3b5e258fdc1ab7737dfc90ad\ndummyetag\n0\n",
        encoding="utf-8",
    )

    calls: list[dict] = []
    fake_hub = types.ModuleType("huggingface_hub")

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return None  # simulate offline or stop after verifying re-download attempted

    fake_hub.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(intent_mod, "_MODEL_DIR_CWD", fake_cwd)
    monkeypatch.setattr(intent_mod, "_MODEL_CACHE_DIR", fake_cache)

    with pytest.warns(RuntimeWarning):
        detector = intent_mod.IntentClassifier()

    assert len(calls) == 1, "Expected IntentClassifier to re-download stale cache"
    assert calls[0].get("revision") == getattr(intent_mod, "HF_MODEL_REVISION", None)
    assert not detector.is_available()


def test_skip_intent_does_not_download_or_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """PromptGate(skip_intent=True) must not download or load the intent model."""
    monkeypatch.setattr(intent_mod, "_MODEL_DIR_CWD", tmp_path / "no_cwd_model")
    monkeypatch.setattr(intent_mod, "_MODEL_CACHE_DIR", tmp_path / "no_cache_model")

    download_called = False

    def fail_download() -> None:
        nonlocal download_called
        download_called = True
        raise AssertionError("_download_from_hub must not be called when skip_intent=True")

    monkeypatch.setattr(intent_mod.IntentClassifier, "_download_from_hub", staticmethod(fail_download))

    gate = PromptGate(skip_semantic=True, skip_intent=True)
    assert not download_called
    assert not gate.intent_detector.is_available()
    result = gate.check("hello world")
    assert any("skipped" in s for s in result["signals_checked"] if "intent" in s)
