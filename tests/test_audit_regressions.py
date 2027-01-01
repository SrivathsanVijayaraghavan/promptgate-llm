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


def test_local_model_dir_ignored_without_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """./models/intent_classifier must NOT be loaded implicitly just because it exists."""
    fake_cwd = tmp_path / "models" / "intent_classifier"
    fake_cwd.mkdir(parents=True)
    monkeypatch.setattr(intent_mod, "_MODEL_DIR_CWD", fake_cwd)
    monkeypatch.setattr(intent_mod, "_CACHE_ROOT", tmp_path / "no_cache_root")
    monkeypatch.delenv("PROMPTGATE_ALLOW_LOCAL_MODEL", raising=False)

    download_called = False

    def fake_download(backend: str | None = None) -> None:
        nonlocal download_called
        download_called = True
        return None

    pipeline_called_with: list[str] = []

    def fake_pipeline(*args, **kwargs):
        pipeline_called_with.append(str(kwargs.get("model")))
        raise RuntimeError("stop after recording model path")

    monkeypatch.setattr(intent_mod.IntentClassifier, "_download_from_hub", staticmethod(fake_download))
    monkeypatch.setattr(intent_mod, "hf_pipeline", fake_pipeline)

    with pytest.warns(RuntimeWarning):
        detector = intent_mod.IntentClassifier(backend="legacy")

    assert download_called, "Must fall through to Hub cache/download when local opt-in is absent"
    assert not pipeline_called_with, f"Must not attempt local cwd model: {pipeline_called_with}"
    assert not detector.is_available()


def test_local_model_dir_loaded_with_arg_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """allow_local_model=True must opt in to ./models/intent_classifier."""
    fake_cwd = tmp_path / "models" / "intent_classifier"
    fake_cwd.mkdir(parents=True)
    fake_cache = tmp_path / "no_cache"
    monkeypatch.setattr(intent_mod, "_MODEL_DIR_CWD", fake_cwd)
    monkeypatch.setattr(intent_mod, "_MODEL_CACHE_DIR", fake_cache)
    monkeypatch.delenv("PROMPTGATE_ALLOW_LOCAL_MODEL", raising=False)

    pipeline_called_with: list[str] = []

    def fake_pipeline(*args, **kwargs):
        pipeline_called_with.append(str(kwargs.get("model")))
        return object()

    def fail_download() -> None:
        raise AssertionError("_download_from_hub must not run when opted-in local dir exists")

    monkeypatch.setattr(intent_mod.IntentClassifier, "_download_from_hub", staticmethod(fail_download))
    monkeypatch.setattr(intent_mod, "hf_pipeline", fake_pipeline)

    detector = intent_mod.IntentClassifier(backend="legacy", allow_local_model=True)
    assert detector.is_available()
    assert pipeline_called_with == [str(fake_cwd)]


def test_local_model_dir_loaded_with_env_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """PROMPTGATE_ALLOW_LOCAL_MODEL=1 must opt in to ./models/intent_classifier."""
    fake_cwd = tmp_path / "models" / "intent_classifier"
    fake_cwd.mkdir(parents=True)
    fake_cache = tmp_path / "no_cache"
    monkeypatch.setattr(intent_mod, "_MODEL_DIR_CWD", fake_cwd)
    monkeypatch.setattr(intent_mod, "_MODEL_CACHE_DIR", fake_cache)
    monkeypatch.setenv("PROMPTGATE_ALLOW_LOCAL_MODEL", "1")

    pipeline_called_with: list[str] = []

    def fake_pipeline(*args, **kwargs):
        pipeline_called_with.append(str(kwargs.get("model")))
        return object()

    def fail_download() -> None:
        raise AssertionError("_download_from_hub must not run when env opt-in local dir exists")

    monkeypatch.setattr(intent_mod.IntentClassifier, "_download_from_hub", staticmethod(fail_download))
    monkeypatch.setattr(intent_mod, "hf_pipeline", fake_pipeline)

    detector = intent_mod.IntentClassifier(backend="legacy")
    assert detector.is_available()
    assert pipeline_called_with == [str(fake_cwd)]


def test_intent_unavailable_surfaced_in_check_and_logs_default_fail_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """When classifier is unavailable (default fail_closed=False), check() stays
    fail-open (ALLOW on clean input) while surfacing degradation in result and logs."""
    import json
    import logging

    monkeypatch.setattr(intent_mod, "_MODEL_DIR_CWD", tmp_path / "no_cwd_model")
    monkeypatch.setattr(intent_mod, "_MODEL_CACHE_DIR", tmp_path / "no_cache_model")
    monkeypatch.setattr(
        intent_mod.IntentClassifier,
        "_download_from_hub",
        staticmethod(lambda backend=None: None),
    )

    log_path = tmp_path / "audit.jsonl"
    with pytest.warns(RuntimeWarning):
        gate = PromptGate(skip_semantic=True, log_mode=True, log_path=str(log_path))

    assert not gate.intent_detector.is_available()
    with caplog.at_level(logging.WARNING, logger="promptgate"):
        result = gate.check("hello world")

    assert set(result.keys()) == {
        "decision", "confidence", "risk_level",
        "threat_categories", "signals", "signals_checked", "message",
    }
    assert len(result["signals_checked"]) == 3
    assert result["decision"] == "ALLOW"
    assert any("UNAVAILABLE" in s for s in result["signals_checked"] if s.startswith("intent:"))
    assert "unavailable" in result["message"].lower()
    assert any("unavailable" in rec.message.lower() for rec in caplog.records)

    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["degraded"] is True
    assert record["intent_unavailable_reason"]


def test_intent_unavailable_fail_closed_blocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """With fail_closed=True, an unavailable intent classifier must BLOCK."""
    import json
    import logging

    monkeypatch.setattr(intent_mod, "_MODEL_DIR_CWD", tmp_path / "no_cwd_model")
    monkeypatch.setattr(intent_mod, "_MODEL_CACHE_DIR", tmp_path / "no_cache_model")
    monkeypatch.setattr(
        intent_mod.IntentClassifier,
        "_download_from_hub",
        staticmethod(lambda backend=None: None),
    )

    log_path = tmp_path / "audit_fc.jsonl"
    with pytest.warns(RuntimeWarning):
        gate = PromptGate(
            skip_semantic=True,
            fail_closed=True,
            log_mode=True,
            log_path=str(log_path),
        )

    assert not gate.intent_detector.is_available()
    with caplog.at_level(logging.WARNING, logger="promptgate"):
        result = gate.check("hello world")

    assert set(result.keys()) == {
        "decision", "confidence", "risk_level",
        "threat_categories", "signals", "signals_checked", "message",
    }
    assert len(result["signals_checked"]) == 3
    assert result["decision"] == "BLOCK"
    assert result["confidence"] == 1.0
    assert result["risk_level"] == "high"
    assert any("UNAVAILABLE" in s for s in result["signals_checked"] if s.startswith("intent:"))
    assert "unavailable" in result["message"].lower()
    assert any("unavailable" in rec.message.lower() for rec in caplog.records)

    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["degraded"] is True
    assert record["intent_unavailable_reason"]
