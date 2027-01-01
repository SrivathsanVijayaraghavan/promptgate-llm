"""
detector/intent.py
------------------
Pluggable intent classifier for implicit and indirect prompt injection attacks.

Supported backends (all pinned to exact HuggingFace Hub commit SHAs):
  - ``"horizon"`` (default): ``Horizon-Labs/prompt-injection-guard-base``
    (Apache-2.0, mmBERT-base / ModernBERT, threshold 0.50, sliding window
    window=2048 / stride=512 max aggregation per model card).
  - ``"piguard"`` (opt-in): ``leolee99/PIGuard``
    (MIT, DeBERTa-v3-base, threshold 0.50 / argmax, max_length=512,
    ``safetensors``). Requires explicit ``trust_remote_code=True`` consent;
    both model and ``code_revision`` are pinned.
  - ``"legacy"``: ``srivathsan-vijayaraghavan/promptgate-intent-classifier``
    (DistilBERT fine-tuned on deepset/prompt-injections + auxiliary sets,
    threshold 0.70, max_length=512). Supports explicit opt-in local override
    from ``./models/intent_classifier/`` via ``allow_local_model=True`` or
    ``PROMPTGATE_ALLOW_LOCAL_MODEL=1``.

Requires the optional [intent] extras:
    pip install promptgate-llm[intent]

If transformers is not installed or the model cannot be downloaded/loaded, the
detector degrades gracefully (``is_available()`` returns False,
``unavailable_reason`` is populated, and ``detect()`` returns ``[]``).
"""

import os
import warnings
from pathlib import Path
from typing import Any

_IMPORT_ERROR: Exception | None = None

try:
    import torch  # type: ignore[import]
    from transformers import (  # type: ignore[import]
        AutoModelForSequenceClassification,
        AutoTokenizer,
        pipeline as hf_pipeline,
    )
except ImportError as exc:
    _IMPORT_ERROR = exc
    torch = None  # type: ignore[assignment]
    AutoModelForSequenceClassification = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    hf_pipeline = None  # type: ignore[assignment]

DEFAULT_BACKEND = "horizon"

# Backend registry — every Hub repo, model revision, code revision, label
# convention, default threshold, and long-text strategy is pinned explicitly.
BACKENDS: dict[str, dict[str, Any]] = {
    "horizon": {
        "repo_id": "Horizon-Labs/prompt-injection-guard-base",
        "revision": "ada120c45cc8b32ef3e692b84f9cb3810bb3ed89",
        "code_revision": None,
        "trust_remote_code": False,
        "default_threshold": 0.50,
        "injection_labels": ("INJECTION", "LABEL_1"),
        "max_length": 2048,
        "stride": 512,
        "sliding_window": True,
        "preserve_raw_text": True,
        "use_safetensors": True,
        "cache_subdir": "intent_classifier_horizon",
        "allow_patterns": [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ],
    },
    "piguard": {
        "repo_id": "leolee99/PIGuard",
        "revision": "dd78b24e330193a22d2293ac66922dd4f982f563",
        "code_revision": "dd78b24e330193a22d2293ac66922dd4f982f563",
        "trust_remote_code": True,
        "default_threshold": 0.50,
        "injection_labels": ("injection", "INJECTION", "LABEL_1"),
        "max_length": 512,
        "stride": 0,
        "sliding_window": False,
        "preserve_raw_text": True,
        "use_safetensors": True,
        "cache_subdir": "intent_classifier_piguard",
        "allow_patterns": [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
            "modeling_piguard.py",
            "__init__.py",
        ],
    },
    "legacy": {
        "repo_id": "srivathsan-vijayaraghavan/promptgate-intent-classifier",
        "revision": "d7b34b49a255c9cf07dbb956ffd7b6e1f9f3df12",
        "code_revision": None,
        "trust_remote_code": False,
        "default_threshold": 0.70,
        "injection_labels": ("INJECTION", "LABEL_1"),
        "max_length": 512,
        "stride": 0,
        "sliding_window": False,
        "preserve_raw_text": False,
        "use_safetensors": True,
        "cache_subdir": "intent_classifier",
        "allow_patterns": [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    },
}

# Backwards-compatible module constants pointing to the default backend
# (and legacy-specific paths/constants kept for callers & tests).
HF_MODEL_REPO = BACKENDS[DEFAULT_BACKEND]["repo_id"]
HF_MODEL_REVISION = BACKENDS[DEFAULT_BACKEND]["revision"]
_INFERENCE_ALLOW_PATTERNS = list(BACKENDS[DEFAULT_BACKEND]["allow_patterns"])

_HF_MODEL_METADATA_REL = Path(".cache") / "huggingface" / "download" / "model.safetensors.metadata"
_REVISION_SENTINEL_NAME = ".promptgate_revision"

_MODEL_DIR_CWD = Path.cwd() / "models" / "intent_classifier"
_LOCAL_MODEL_ENV_VAR = "PROMPTGATE_ALLOW_LOCAL_MODEL"

_CACHE_ROOT = Path.home() / ".cache" / "promptgate"
_MODEL_CACHE_DIR = _CACHE_ROOT / BACKENDS[DEFAULT_BACKEND]["cache_subdir"]

# Severity kept unchanged (0.75).
_SEVERITY = 0.75

# Default threshold matches the default backend (Horizon-Labs model card: 0.50).
# Legacy backend keeps its historical 0.70 default when selected.
_PROB_THRESHOLD = BACKENDS[DEFAULT_BACKEND]["default_threshold"]


class IntentClassifier:
    """Detect prompt injection intent using a pluggable, pinned classifier backend."""

    def __init__(
        self,
        threshold: float | None = None,
        load_model: bool = True,
        allow_local_model: bool = False,
        backend: str = DEFAULT_BACKEND,
        trust_remote_code: bool = False,
    ) -> None:
        """Load the configured intent classifier backend.

        Args:
            threshold: Minimum INJECTION probability to emit a signal. When None,
                       uses the selected backend's model-card default
                       (0.50 for horizon/piguard, 0.70 for legacy).
            load_model: If False, skip all cache inspection, Hub downloads,
                        and model loading (used when skip_intent=True).
            allow_local_model: If True (or if PROMPTGATE_ALLOW_LOCAL_MODEL is
                               set to 1/true/yes), allow loading the legacy
                               local override from ./models/intent_classifier/.
                               Defaults to False (explicit opt-in only).
            backend: One of ``"horizon"`` (default), ``"piguard"``, or ``"legacy"``.
            trust_remote_code: Must be explicitly True when ``backend="piguard"``
                               because PIGuard defines custom model code
                               (``modeling_piguard.py``). Raises ``ValueError``
                               otherwise.
        """
        if backend not in BACKENDS:
            raise ValueError(
                f"Unknown intent backend {backend!r}. "
                f"Choose from: {sorted(BACKENDS)}"
            )
        spec = BACKENDS[backend]

        if spec["trust_remote_code"] and not trust_remote_code:
            raise ValueError(
                f"Backend {backend!r} ({spec['repo_id']}) requires custom remote code "
                f"(modeling_piguard.py, pinned to revision {spec['code_revision']}). "
                "Pass trust_remote_code=True to explicitly consent."
            )

        self.backend = backend
        self._spec = spec
        self.trust_remote_code = bool(trust_remote_code)
        self.threshold = (
            float(spec["default_threshold"]) if threshold is None else float(threshold)
        )
        self.preserve_raw_text = bool(spec["preserve_raw_text"])
        self._available = False
        self._classifier = None
        self._tokenizer = None
        self._model = None
        self._injection_label_id = 1
        self.unavailable_reason: str | None = None
        self.model_path: str | None = None
        self.model_revision: str | None = None
        self.code_revision: str | None = spec["code_revision"]

        if not load_model:
            return

        if _IMPORT_ERROR is not None:
            self.unavailable_reason = f"transformers not installed: {_IMPORT_ERROR}"
            warnings.warn(
                f"IntentClassifier ({backend}): {_IMPORT_ERROR}. "
                "Intent detection disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        cache_dir = self._cache_dir_for(backend)
        expected_rev = spec["revision"]
        repo_id = spec["repo_id"]

        # 1. Local override — ONLY for legacy backend with explicit opt-in.
        use_local = (
            backend == "legacy"
            and self._local_model_opted_in(allow_local_model)
            and _MODEL_DIR_CWD.is_dir()
        )
        if use_local:
            model_dir = _MODEL_DIR_CWD

        # 2. Cached Hub model, ONLY if its recorded revision matches the pin.
        elif cache_dir.is_dir() and self._is_cache_current(cache_dir, expected_rev):
            model_dir = cache_dir

        # 3. Missing or stale cache — download the pinned revision (inference files only).
        else:
            if cache_dir.is_dir():
                cached_rev = self._read_cached_revision(cache_dir)
                warnings.warn(
                    f"IntentClassifier ({backend}): cached model at '{cache_dir}' has "
                    f"revision {cached_rev!r} (expected {expected_rev!r}); "
                    "re-downloading pinned revision.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            model_dir = self._download_from_hub(backend=backend)
            if model_dir is None:
                self.unavailable_reason = (
                    f"backend '{backend}' not cached at pinned revision {expected_rev[:10]} "
                    f"and download from '{repo_id}' failed or is unavailable"
                )
                warnings.warn(
                    f"IntentClassifier ({backend}): not cached at pinned revision "
                    f"'{expected_rev}' in '{cache_dir}', and download from '{repo_id}' "
                    "failed or is unavailable. Intent detection disabled.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return

        try:
            self._load_backend(model_dir, use_local=use_local)
            self._available = True
            self.unavailable_reason = None
            self.model_path = str(model_dir)
            if use_local:
                self.model_revision = self._read_cached_revision(model_dir) or "local"
            else:
                self.model_revision = self._read_cached_revision(model_dir) or expected_rev
        except Exception as exc:
            self.unavailable_reason = (
                f"failed to load backend '{backend}' from '{model_dir}': {exc}"
            )
            warnings.warn(
                f"IntentClassifier ({backend}): failed to load model from "
                f"'{model_dir}': {exc}. Intent detection disabled.",
                RuntimeWarning,
                stacklevel=2,
            )

    @classmethod
    def _cache_dir_for(cls, backend: str) -> Path:
        """Resolve cache directory for a backend.

        Honors monkeypatched ``_MODEL_CACHE_DIR`` for the default backend so
        unit tests remain isolated without touching the user's real cache.
        """
        if backend == DEFAULT_BACKEND:
            return _MODEL_CACHE_DIR
        return _CACHE_ROOT / BACKENDS[backend]["cache_subdir"]

    def _load_backend(self, model_dir: Path, use_local: bool) -> None:
        spec = self._spec
        model_str = str(model_dir)
        code_rev = spec["code_revision"] if not use_local else None
        if spec["sliding_window"] or spec["trust_remote_code"]:
            # Direct tokenizer + model path supports:
            #  - Horizon-Labs sliding-window max-over-windows (window=2048, stride=512)
            #  - PIGuard pinned code_revision + safetensors + explicit consent
            self._tokenizer = AutoTokenizer.from_pretrained(model_str)
            load_kwargs: dict[str, Any] = {
                "use_safetensors": bool(spec["use_safetensors"]),
            }
            if spec["trust_remote_code"]:
                load_kwargs["trust_remote_code"] = True
                if code_rev is not None:
                    load_kwargs["code_revision"] = code_rev
                if not use_local:
                    load_kwargs["revision"] = spec["revision"]
            self._model = AutoModelForSequenceClassification.from_pretrained(
                model_str, **load_kwargs
            ).eval()
            id2label = getattr(self._model.config, "id2label", {}) or {}
            inj_labels = {lbl.lower() for lbl in spec["injection_labels"]}
            self._injection_label_id = next(
                (int(k) for k, v in id2label.items() if str(v).lower() in inj_labels),
                1,
            )
            self._classifier = None
        else:
            self._classifier = hf_pipeline(
                "text-classification",
                model=model_str,
                tokenizer=model_str,
                truncation=True,
                max_length=int(spec["max_length"]),
            )
            self._tokenizer = None
            self._model = None

    @staticmethod
    def _local_model_opted_in(allow_local_model: bool) -> bool:
        """Return True only when local cwd model loading is explicitly enabled."""
        if allow_local_model:
            return True
        return os.environ.get(_LOCAL_MODEL_ENV_VAR, "").strip().lower() in (
            "1",
            "true",
            "yes",
        )

    @staticmethod
    def _read_cached_revision(cache_dir: Path) -> str | None:
        """Read the Hub commit SHA recorded in a local cache directory."""
        hf_meta = cache_dir / _HF_MODEL_METADATA_REL
        if hf_meta.is_file():
            try:
                lines = hf_meta.read_text(encoding="utf-8").strip().splitlines()
                if lines and lines[0].strip():
                    return lines[0].strip()
            except OSError:
                pass
        sentinel = cache_dir / _REVISION_SENTINEL_NAME
        if sentinel.is_file():
            try:
                val = sentinel.read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                pass
        return None

    @classmethod
    def _is_cache_current(cls, cache_dir: Path, expected_revision: str | None = None) -> bool:
        """Return True iff cache_dir matches expected_revision (defaults to HF_MODEL_REVISION)."""
        target = HF_MODEL_REVISION if expected_revision is None else expected_revision
        return cls._read_cached_revision(cache_dir) == target

    @staticmethod
    def _download_from_hub(backend: str = DEFAULT_BACKEND) -> "Path | None":
        """Download the pinned classifier (inference files only, no checkpoints/)
        for ``backend`` into its local cache directory.
        """
        if backend not in BACKENDS:
            raise ValueError(
                f"Unknown intent backend {backend!r}. Choose from: {sorted(BACKENDS)}"
            )
        spec = BACKENDS[backend]
        cache_dir = IntentClassifier._cache_dir_for(backend)
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import]
        except ImportError:
            return None

        try:
            cache_dir.parent.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=spec["repo_id"],
                revision=spec["revision"],
                local_dir=str(cache_dir),
                allow_patterns=list(spec["allow_patterns"]),
            )
            if not cache_dir.is_dir():
                return None
            try:
                (cache_dir / _REVISION_SENTINEL_NAME).write_text(
                    spec["revision"] + "\n", encoding="utf-8"
                )
            except OSError:
                pass
            return cache_dir
        except Exception:
            return None

    def _predict_injection_prob(self, text: str) -> float:
        spec = self._spec
        if self._model is not None and self._tokenizer is not None:
            if spec["sliding_window"]:
                enc = self._tokenizer(
                    text,
                    truncation=True,
                    max_length=int(spec["max_length"]),
                    stride=int(spec["stride"]),
                    return_overflowing_tokens=True,
                    padding=True,
                    return_tensors="pt",
                )
                enc.pop("overflow_to_sample_mapping", None)
                with torch.no_grad():
                    logits = self._model(**enc).logits
                    probs = torch.softmax(logits, dim=-1)[:, self._injection_label_id]
                return float(probs.max().item())
            enc = self._tokenizer(
                text,
                truncation=True,
                max_length=int(spec["max_length"]),
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                ).logits
                probs = torch.softmax(logits, dim=-1)[0]
            return float(probs[self._injection_label_id].item())

        result = self._classifier(text)[0]
        label = str(result["label"])
        score = float(result["score"])
        inj_labels = {lbl.lower() for lbl in spec["injection_labels"]}
        is_injection_label = label.lower() in inj_labels
        return score if is_injection_label else 1.0 - score

    def detect(self, text: str) -> list[dict[str, Any]]:
        """Classify text for prompt injection intent using the configured backend.

        Returns:
            List with one signal dict if injection probability >= threshold,
            empty list otherwise.
        """
        if not self._available or not text or not text.strip():
            return []

        try:
            injection_prob = self._predict_injection_prob(text)
        except Exception as exc:
            warnings.warn(
                f"IntentClassifier ({self.backend}).detect: inference failed: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return []

        if injection_prob < self.threshold:
            return []

        return [{
            "signal":   "intent_injection",
            "severity": _SEVERITY,
            "matched":  f"intent classifier ({self.backend}): INJECTION probability {injection_prob:.2f}",
            "category": "intent_injection",
        }]

    def is_available(self) -> bool:
        """Return True if the model loaded and detection is active."""
        return self._available
