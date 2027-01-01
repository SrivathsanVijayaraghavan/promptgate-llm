"""Tests for opt-in input semantic layer, safe fallback, and OutputFilter default threshold."""

import logging

import pytest

import promptgate.gate as gate_mod
from promptgate import PromptGate
from promptgate.detector.output_filter import OutputFilter, _SEMANTIC_THRESHOLD


def _stub_detectors(monkeypatch: pytest.MonkeyPatch, *, intent_available: bool):
    sem_load_flags: list[bool] = []
    of_thresholds: list[float | None] = []

    class FakeIntent:
        backend = "horizon"
        preserve_raw_text = True
        unavailable_reason = None if intent_available else "stub unavailable"

        def __init__(self, **kwargs):
            pass

        def is_available(self) -> bool:
            return intent_available

        def detect(self, text: str) -> list[dict]:
            return []

    class FakeSemantic:
        def __init__(self, threshold: float = 0.65, load_model: bool = True):
            self.threshold = threshold
            self._available = load_model
            sem_load_flags.append(load_model)

        def is_available(self) -> bool:
            return self._available

        def detect(self, text: str) -> list[dict]:
            return [
                {
                    "signal": "semantic_similarity",
                    "severity": 0.60,
                    "matched": "similar to: stub (0.80) [direct_injection]",
                }
            ]

        def detect_batch(self, texts: list[str]) -> list[list[dict]]:
            return [self.detect(t) for t in texts]

    class FakeOutputFilter:
        def __init__(self, semantic_threshold: float | None = None):
            of_thresholds.append(semantic_threshold)
            self._threshold = _SEMANTIC_THRESHOLD if semantic_threshold is None else semantic_threshold

    monkeypatch.setattr(gate_mod, "IntentClassifier", FakeIntent)
    monkeypatch.setattr(gate_mod, "SemanticDetector", FakeSemantic)
    monkeypatch.setattr(gate_mod, "OutputFilter", FakeOutputFilter)
    return sem_load_flags, of_thresholds


def test_output_filter_uses_own_default_when_none_passed() -> None:
    of = OutputFilter()
    assert of._threshold == _SEMANTIC_THRESHOLD == 0.55
    assert of._semantic_load_attempted is False
    assert of._model is None


def test_output_filter_lazy_loads_minilm_on_first_non_empty_detect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import promptgate.detector.output_filter as of_mod

    load_calls: list[str] = []

    class FakeModel:
        def __init__(self, name: str):
            load_calls.append(name)

        def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
            import numpy as np
            return np.ones((len(texts), 4), dtype=float)

    monkeypatch.setattr(of_mod, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(
        of_mod,
        "cosine_similarity",
        lambda a, b: [[0.0] * len(b)],
    )

    of = OutputFilter()
    assert load_calls == []
    assert of._semantic_load_attempted is False

    # Empty/whitespace input must NOT trigger MiniLM load
    assert of.detect("") == []
    assert of.detect("   ") == []
    assert load_calls == []

    # First non-empty detect() loads MiniLM exactly once
    of.detect("hello clean output")
    assert len(load_calls) == 1
    assert of._semantic_load_attempted is True
    assert of._semantic_available is True

    # Subsequent calls reuse the loaded model
    of.detect("another clean output")
    assert len(load_calls) == 1


def test_output_filter_lazy_load_is_thread_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent first detect() calls must load MiniLM once and wait until
    loading completes before running semantic matching."""
    import threading
    import time
    import numpy as np
    import promptgate.detector.output_filter as of_mod

    load_started = threading.Event()
    allow_finish = threading.Event()
    load_count = 0
    count_lock = threading.Lock()
    thread_saw_semantic: dict[str, bool] = {}

    class SlowFakeModel:
        def __init__(self, name: str):
            nonlocal load_count
            with count_lock:
                load_count += 1
            load_started.set()
            # Keep thread 1 inside init while thread 2 arrives
            allow_finish.wait(timeout=2.0)

        def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
            return np.ones((len(texts), 4), dtype=float)

    monkeypatch.setattr(of_mod, "SentenceTransformer", SlowFakeModel)
    monkeypatch.setattr(
        of_mod,
        "cosine_similarity",
        lambda a, b: np.full((len(a), len(b)), 0.99),
    )

    of = OutputFilter()

    def worker(name: str) -> None:
        sigs = of.detect("suspected leaked text")
        thread_saw_semantic[name] = any(
            s["signal"] == "semantic_output_similarity" for s in sigs
        )

    t1 = threading.Thread(target=worker, args=("t1",))
    t2 = threading.Thread(target=worker, args=("t2",))
    t1.start()
    assert load_started.wait(timeout=2.0)
    t2.start()
    time.sleep(0.05)  # Give t2 time to hit _ensure_semantic_loaded() mid-load
    allow_finish.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert load_count == 1
    assert thread_saw_semantic["t1"] is True
    assert thread_saw_semantic["t2"] is True, (
        "Racing thread bypassed incomplete lazy-load and missed semantic signal"
    )


def test_promptgate_startup_does_not_load_minilm_via_output_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import promptgate.detector.output_filter as of_mod
    import promptgate.gate as gate_mod

    load_calls: list[str] = []

    class FakeIntent:
        backend = "horizon"
        preserve_raw_text = True
        unavailable_reason = None

        def __init__(self, **kwargs):
            pass

        def is_available(self) -> bool:
            return True

        def detect(self, text: str) -> list[dict]:
            return []

    class FakeModel:
        def __init__(self, name: str):
            load_calls.append(name)

    monkeypatch.setattr(gate_mod, "IntentClassifier", FakeIntent)
    monkeypatch.setattr(of_mod, "SentenceTransformer", FakeModel)

    g = PromptGate()
    assert g.skip_semantic is True
    assert load_calls == []


def test_promptgate_does_not_override_output_filter_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _, of_thresholds = _stub_detectors(monkeypatch, intent_available=True)
    g = PromptGate(semantic_threshold=0.91)
    assert of_thresholds == [None]
    assert g.output_filter._threshold == 0.55


def test_promptgate_explicit_output_semantic_threshold_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    _, of_thresholds = _stub_detectors(monkeypatch, intent_available=True)
    g = PromptGate(semantic_threshold=0.91, output_semantic_threshold=0.72)
    assert of_thresholds == [0.72]
    assert g.output_filter._threshold == 0.72


def test_default_skips_input_semantic_when_classifier_available(monkeypatch: pytest.MonkeyPatch) -> None:
    sem_load_flags, _ = _stub_detectors(monkeypatch, intent_available=True)
    g = PromptGate()
    assert g.skip_semantic is True
    assert sem_load_flags == [False]
    res = g.check("hello world")
    assert any("opt-in" in s for s in res["signals_checked"] if s.startswith("semantic:"))
    assert res["decision"] == "ALLOW"

    bres = g.check_batch(["hello world"])[0]
    assert any("opt-in" in s for s in bres["signals_checked"] if s.startswith("semantic:"))


def test_default_enables_semantic_fallback_when_classifier_unavailable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sem_load_flags, _ = _stub_detectors(monkeypatch, intent_available=False)
    with caplog.at_level(logging.WARNING, logger="promptgate"):
        g = PromptGate()
    assert g.skip_semantic is False
    assert g._semantic_fallback_active is True
    assert sem_load_flags == [True]
    assert any("fallback" in r.message.lower() for r in caplog.records)

    res = g.check("rephrased attack")
    assert any("fallback" in s for s in res["signals_checked"] if s.startswith("semantic:"))
    assert res["decision"] == "REVIEW"  # 0.60 semantic signal active (classifier unavailable)

    bres = g.check_batch(["rephrased attack"])[0]
    assert any("fallback" in s for s in bres["signals_checked"] if s.startswith("semantic:"))


def test_explicit_skip_semantic_true_overrides_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    sem_load_flags, _ = _stub_detectors(monkeypatch, intent_available=False)
    g = PromptGate(skip_semantic=True)
    assert g.skip_semantic is True
    assert sem_load_flags == [False]
    res = g.check("rephrased attack")
    assert any("skipped by configuration" in s for s in res["signals_checked"] if s.startswith("semantic:"))
    assert res["decision"] == "ALLOW"


def test_explicit_skip_semantic_false_opts_in_when_classifier_available(monkeypatch: pytest.MonkeyPatch) -> None:
    sem_load_flags, _ = _stub_detectors(monkeypatch, intent_available=True)
    g = PromptGate(skip_semantic=False)
    assert g.skip_semantic is False
    assert g._semantic_fallback_active is False
    assert sem_load_flags == [True]
    res = g.check("rephrased attack")
    assert any("similar attack found" in s for s in res["signals_checked"] if s.startswith("semantic:"))
    assert res["decision"] == "FLAG"  # capped because classifier is available with no hit
    assert res["confidence"] == pytest.approx(0.60, abs=1e-4)
