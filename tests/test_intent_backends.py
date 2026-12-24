"""Tests for pluggable intent classifier backends, pinning, consent, and fail-closed."""

import sys
import types
from pathlib import Path

import pytest

from promptgate import PromptGate
from promptgate.detector import intent as intent_mod


def test_default_backend_is_horizon() -> None:
    assert intent_mod.DEFAULT_BACKEND == "horizon"
    assert intent_mod.BACKENDS["horizon"]["repo_id"] == "Horizon-Labs/prompt-injection-guard-base"
    assert intent_mod.BACKENDS["horizon"]["revision"] == "ada120c45cc8b32ef3e692b84f9cb3810bb3ed89"
    assert intent_mod.BACKENDS["horizon"]["default_threshold"] == 0.50
    assert intent_mod.BACKENDS["horizon"]["sliding_window"] is True
    assert intent_mod.BACKENDS["horizon"]["max_length"] == 2048
    assert intent_mod.BACKENDS["horizon"]["stride"] == 512


def test_all_backends_have_pinned_revisions() -> None:
    for name, spec in intent_mod.BACKENDS.items():
        rev = spec["revision"]
        assert isinstance(rev, str) and len(rev) == 40, f"{name} revision not pinned SHA-40"
        if spec["trust_remote_code"]:
            crev = spec["code_revision"]
            assert isinstance(crev, str) and len(crev) == 40, f"{name} code_revision not pinned"
            assert crev == rev


def test_unknown_backend_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown intent backend"):
        intent_mod.IntentClassifier(backend="nonexistent", load_model=False)


def test_piguard_requires_explicit_trust_remote_code_consent() -> None:
    with pytest.raises(ValueError, match="trust_remote_code=True"):
        intent_mod.IntentClassifier(backend="piguard", load_model=False)

    with pytest.raises(ValueError, match="trust_remote_code=True"):
        PromptGate(intent_backend="piguard", skip_semantic=True)


def test_piguard_allowed_with_consent_and_pins_code_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_cache = tmp_path / "cache_piguard"
    fake_cache.mkdir(parents=True)
    piguard_rev = intent_mod.BACKENDS["piguard"]["revision"]
    (fake_cache / intent_mod._REVISION_SENTINEL_NAME).write_text(piguard_rev + "\n", encoding="utf-8")

    monkeypatch.setattr(intent_mod, "_CACHE_ROOT", tmp_path)
    # _cache_dir_for("piguard") joins _CACHE_ROOT / "intent_classifier_piguard"
    pg_dir = tmp_path / intent_mod.BACKENDS["piguard"]["cache_subdir"]
    pg_dir.mkdir(parents=True)
    (pg_dir / intent_mod._REVISION_SENTINEL_NAME).write_text(piguard_rev + "\n", encoding="utf-8")

    captured_model_kwargs: dict = {}

    class FakeModel:
        config = types.SimpleNamespace(id2label={0: "benign", 1: "injection"})

        def eval(self):
            return self

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            captured_model_kwargs.update(kwargs)
            return FakeModel()

    class FakeAutoTok:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return object()

    monkeypatch.setattr(intent_mod, "AutoModelForSequenceClassification", FakeAutoModel)
    monkeypatch.setattr(intent_mod, "AutoTokenizer", FakeAutoTok)

    ic = intent_mod.IntentClassifier(backend="piguard", trust_remote_code=True)
    assert ic.is_available()
    assert ic.backend == "piguard"
    assert ic.threshold == 0.50
    assert ic.model_revision == piguard_rev
    assert ic.code_revision == piguard_rev
    assert captured_model_kwargs["trust_remote_code"] is True
    assert captured_model_kwargs["code_revision"] == piguard_rev
    assert captured_model_kwargs["revision"] == piguard_rev
    assert captured_model_kwargs["use_safetensors"] is True


def test_download_from_hub_pins_revision_per_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict] = []
    fake_hub = types.ModuleType("huggingface_hub")

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        p = Path(kwargs["local_dir"])
        p.mkdir(parents=True, exist_ok=True)
        return str(p)

    fake_hub.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(intent_mod, "_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(intent_mod, "_MODEL_CACHE_DIR", tmp_path / "horizon")

    for name in ("horizon", "piguard", "legacy"):
        intent_mod.IntentClassifier._download_from_hub(backend=name)

    assert len(calls) == 3
    for call, name in zip(calls, ("horizon", "piguard", "legacy")):
        spec = intent_mod.BACKENDS[name]
        assert call["repo_id"] == spec["repo_id"]
        assert call["revision"] == spec["revision"]
        assert "allow_patterns" in call
        assert not any("checkpoint" in p for p in call["allow_patterns"])


def test_horizon_fail_closed_when_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(intent_mod, "_MODEL_CACHE_DIR", tmp_path / "missing_horizon")
    monkeypatch.setattr(
        intent_mod.IntentClassifier,
        "_download_from_hub",
        staticmethod(lambda backend=intent_mod.DEFAULT_BACKEND: None),
    )

    with pytest.warns(RuntimeWarning):
        gate = PromptGate(intent_backend="horizon", skip_semantic=True, fail_closed=True)

    assert not gate.intent_detector.is_available()
    res = gate.check("hello world")
    assert res["decision"] == "BLOCK"
    assert res["confidence"] == 1.0
    assert any("UNAVAILABLE" in s for s in res["signals_checked"] if s.startswith("intent:"))
    assert "horizon" in res["message"].lower()


def test_legacy_backend_uses_070_default_threshold() -> None:
    ic = intent_mod.IntentClassifier(backend="legacy", load_model=False)
    assert ic.threshold == 0.70
    assert ic.preserve_raw_text is False


def test_horizon_backend_uses_050_default_threshold_and_raw_text() -> None:
    ic = intent_mod.IntentClassifier(backend="horizon", load_model=False)
    assert ic.threshold == 0.50
    assert ic.preserve_raw_text is True


def test_horizon_sliding_window_takes_max_over_windows() -> None:
    import torch

    ic = intent_mod.IntentClassifier(backend="horizon", load_model=False)
    ic._available = True
    ic._injection_label_id = 1

    class FakeModel:
        def __call__(self, **kwargs):
            # 2 windows: first SAFE [5, -5], second INJECTION [-5, 5]
            logits = torch.tensor([[5.0, -5.0], [-5.0, 5.0]])
            return types.SimpleNamespace(logits=logits)

    captured_tok_kwargs: dict = {}

    class FakeTokenizer:
        def __call__(self, text, **kwargs):
            captured_tok_kwargs.update(kwargs)
            return {
                "input_ids": torch.zeros((2, 10), dtype=torch.long),
                "overflow_to_sample_mapping": torch.tensor([0, 0]),
            }

    ic._model = FakeModel()
    ic._tokenizer = FakeTokenizer()
    sigs = ic.detect("very long text")
    assert captured_tok_kwargs["max_length"] == 2048
    assert captured_tok_kwargs["stride"] == 512
    assert captured_tok_kwargs["return_overflowing_tokens"] is True
    assert len(sigs) == 1
    assert sigs[0]["signal"] == "intent_injection"
    assert sigs[0]["severity"] == 0.75
