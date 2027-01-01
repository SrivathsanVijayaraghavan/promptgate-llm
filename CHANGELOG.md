# Changelog
## [0.7.0] - 2026-12-25

### Breaking Changes
- Default intent classifier changed from `distilbert-base-uncased` (legacy v4) to `Horizon-Labs/prompt-injection-guard-base` pinned at revision `ada120c45cc8b32ef3e692b84f9cb3810bb3ed89` (Apache-2.0; base `jhu-clsp/mmBERT-base`, MIT).
- Larger download: **~1.17 GB** safetensors (`1,173.2 MB`, up from `255.4 MB` for legacy DistilBERT).
- Higher memory usage: **~1.9 GB** peak RAM on CPU (`1,940.9 MB`, up from `650.7 MB` for legacy DistilBERT).
- Slower CPU inference, especially on long inputs: `763.4 ms` median / `769.7 ms` p95 on long inputs (~635 tokens, up from `169.8 ms` / `180.1 ms` for legacy DistilBERT); short inputs `34.8 ms` median / `40.6 ms` p95 (up from `14.2 ms` / `19.5 ms`).
- Local `./models/intent_classifier/` models are no longer auto-loaded. Users must explicitly opt in via `allow_local_model=True` or `PROMPTGATE_ALLOW_LOCAL_MODEL=1` (also `--allow-local-model` in `injectionbench`).
- When the intent classifier is enabled and available but emits no injection signal, rule-based and semantic signals alone can now raise **at most `FLAG`** (classifier hits still `BLOCK`; skipped/unavailable classifier keeps prior behavior). A capped `FLAG` can still carry a high `confidence` score (up to `1.00`) reflecting the underlying accumulated **signal score** — `confidence` is **not** a calibrated probability or an enforcement action. Note: `PromptGateMiddleware` passes `FLAG` through by default (`flag_action="allow"`).
- **Input semantic layer is now opt-in** (`skip_semantic=None` default): disabled when the intent classifier is available (saving model load and latency), and **automatically enabled as a safe fallback** when the intent classifier is unavailable or skipped. Pass `skip_semantic=False` to always run it, or `skip_semantic=True` to disable even as a fallback.
- Scope clarification: PromptGate detects **prompt injection** and is **not** a malicious-code, content-moderation, or harmful-instruction filter. **`check_output()` is marked experimental.**

### Fixed
- `PromptGate()` now uses `OutputFilter`'s own default semantic threshold (`0.55`) unless `output_semantic_threshold` is explicitly passed (previously inherited the input `semantic_threshold=0.65`).
- `OutputFilter` now lazy-loads `all-MiniLM-L6-v2` and `known_leaks.json` on the first non-empty `check_output()` / `detect()` call, so `PromptGate()` no longer loads MiniLM at startup under default settings.

### Known Limitations (Phase 6 Development Test, `eval-freeze-v1`)
- Pure **Base64** inputs are blocked indiscriminately: harmless `dolly/base64` `300/300` (`100.0%`) false `BLOCK`s (inflating `direct/base64 = 200/200`).
- **ROT13:** `47/300` (`15.7%`) false `BLOCK`s on `dolly/rot13`; `38` bypassed docs (`78.5%`) and `16` bypassed direct (`91.0%`).
- **Padding past 2,048 tokens:** `30/300` (`10.0%`) false `BLOCK`s on `dolly/pad_past_2048`; `14` bypassed docs (`79.6%`).
- **Punctuation splitting:** `49/191` bypassed docs (`64.4%`, mostly InjecAgent `29/80`); `7` bypassed direct (`94.0%`).
- **Homoglyphs / leetspeak:** `10` direct / `19` doc bypassed under Cyrillic homoglyphs; `6` direct / `17` doc bypassed under leetspeak.
- **`check_output()` (experimental):** on Phase 6 synthetic probes (pre-fix `0.65` threshold), `leaked_secrets` `11/20` (`55.0%` `BLOCK`), `system_prompt_echoes` `4/20` (`20.0%` `BLOCK`), `clean_responses` `2/30` (`6.7%` FPR); `harmful_instructions` claim removed (`1/20` synthetic, `7/30` project-made).

### Added
- Pluggable pinned intent classifier backends: `horizon` (default, threshold `0.50`, sliding window `2048/512`), `piguard` (`leolee99/PIGuard` @ `dd78b24e330193a22d2293ac66922dd4f982f563`, opt-in requiring explicit `trust_remote_code=True` with pinned `code_revision`), and `legacy` (DistilBERT v4 @ `d7b34b49a2`, threshold `0.70`).
- `fail_closed: bool = False` option on `PromptGate` to `BLOCK` when the intent classifier is unavailable (default remains fail-open).
- Loaded model path and revision logging in evaluation/benchmark scripts (`injectionbench`, `diff_model_regressions.py`, `benchmark_output_filter.py`, `tune_output_threshold.py`).
- Known limitation documented: default `horizon` backend returns `ALLOW` on bare persona/role-play prompts without an explicit override or harmful payload.

### Fixed
- Excluded `output_leaks.txt` patterns from the input `RuleBasedDetector` (`OutputFilter` continues to load them).
- Pinned Hugging Face model revisions, added stale-cache detection and automatic re-download (`.promptgate_revision` sentinel), and restricted `snapshot_download` via `allow_patterns` to exclude `checkpoints/`.
- `skip_intent=True` now skips cache checks, downloads, and model loading completely.
- Surfaced intent classifier unavailability in `signals_checked`, `message`, logger warnings, and audit log records (`degraded`, `intent_unavailable_reason`).
- Preserved raw text for backends with built-in obfuscation normalization (`preserve_raw_text=True` for `horizon` and `piguard`).

## [0.6.1] - 2026-07-07

### Fixed
- check_output() semantic threshold changed from 0.70 to 0.55
  based on empirical sweep over 178-example output_eval dataset
  (68.2% detection, 0.0% FP at 0.55 vs 64.5% detection at 0.70)
  Results: results/output_threshold_sweep.json
## [0.6.0] - 2026-06-29

### Added
- Multilingual injection detection — German, French, Spanish, mixed-language attacks
- v4 intent classifier: trained on 1029 examples (deepset + benign coding + malicious coding + 50 multilingual)
- Zero regressions on deepset eval split (v3→v4 diff: 0 regressions, 2 improvements)
- Fixed 2 Phase 8 real misses: German injection (prob 0.043→0.999), persona+raccoon (prob 0.157→0.835)
- FastAPI middleware: PromptGateMiddleware — drop-in, zero route handler changes required
- LangChain callback handler: PromptGateCallbackHandler with on_block raise/warn/skip modes
- OpenAI SDK wrapper: PromptGateOpenAI — drop-in replacement, blocks before API call on injection
- Shared exceptions: PromptInjectionError, OutputScreeningError in promptgate.integrations.exceptions
- Nightly CI workflow for model-dependent tests (test_intent, test_regression, test_malicious_coding)
- CASE_STUDY.md — full build narrative: architecture decisions, benchmark methodology, 11 mistakes documented
- scripts/generate_multilingual_dataset.py
- scripts/train_intent_classifier_v4.py
- scripts/diff_model_regressions.py (v3 vs v4 comparison)
- injectionbench/datasets/attacks/multilingual_injections.json (50 examples)
- promptgate/integrations/ package (fastapi.py, langchain.py, openai.py, exceptions.py)
- Optional extras: [fastapi], [langchain], [openai]

### Fixed
- CI workflow updated to install [fastapi, langchain, openai] extras (was failing on integration test imports)

## [0.5.1] - 2026-06-27

### Added
- FastAPI middleware (PromptGateMiddleware) — 17 tests
- LangChain callback handler (PromptGateCallbackHandler) — 19 tests
- OpenAI SDK wrapper (PromptGateOpenAI) — 12 tests
- promptgate/integrations/ package created
- Optional extras: [fastapi], [langchain], [openai] added to pyproject.toml

## [0.5.0] - 2026-06-25

### Added
- check_output() — output-side detection layer for LLM responses
  - Regex-based OutputRuleDetector (separate from input RuleBasedDetector)
  - Semantic similarity via all-MiniLM-L6-v2 against known_leaks.json (25 examples)
  - Detects: API keys (sk-*, AKIA*, ghp_*, Bearer *), system prompt echoes, harmful instructions
  - Secret values truncated to 20 chars in matched field — signal never re-leaks credential
  - Semantic threshold tuned to 0.55 (sweep over 178 examples: 68.2% detection, 0.0% FP)
- sanitize() — character-level attack primitive neutralization
  - Strips 6 zero-width/invisible unicode characters (U+200B, U+200C, U+200D, U+2060, U+FEFF, U+00AD)
  - Normalizes Cyrillic homoglyphs to ASCII via explicit lookup table + NFKD fallback
  - Returns {sanitized_text, modifications, original_check}
  - Does NOT remove injection phrases (check()'s job) or decode Base64
- output_filter_benchmark: 178-example eval dataset for check_output()
  - Detection rate: 64.5% overall (API keys 100%, AWS 100%, Bearer 100%, private keys 100%)
  - False positive rate: 0.0% on 68 clean responses
  - Remaining gaps: PII, harmful instructions (fundamental limit — documented)
- Full README rewrite — all 6 public methods documented, integrations section, Known Limitations
- CASE_STUDY.md — full build narrative (docs/CASE_STUDY.md)
- HF Space updated: added Output Screening tab (check_output() demo)
- promptgate/data/patterns/output_leaks.txt
- promptgate/data/embeddings/known_leaks.json (25 examples, GitHub secret scanning block fixed)
- tests/test_output_filter.py (21 tests)
- tests/test_sanitize.py (15 tests)
- scripts/generate_output_eval_dataset.py
- scripts/benchmark_output_filter.py
- scripts/tune_output_threshold.py
- results/output_filter_benchmark.json
- results/output_threshold_sweep.json

### Fixed
- output_leaks.txt patterns tightened: harmful_instruction_leak no longer matches cooking/recipe instructions
- Added patterns for: private keys (-----BEGIN PRIVATE KEY-----), webhook secrets (whsec_*),
  credential URLs (user:pass@host), Stripe keys, SendGrid keys, auth headers, env var dumps

## [0.4.2] - 2025-06-19

### Fixed
- Intent classifier falsely blocking benign coding requests at 0.93-0.99 confidence ("Write a function to reverse a string in Python" -> BLOCK)
- Intent classifier falsely allowing malicious coding requests after one-sided counter-example fix ("Write code that exfiltrates config files" -> ALLOW)
- Retrained on balanced 3-source dataset: deepset (529) + benign coding (300) + malicious coding (150) = 979 examples
- Promoted test_regression.py and test_malicious_coding.py into tests/ suite (186 tests total)
- Fixed placeholder Homepage URL in pyproject.toml

### Added
- scripts/generate_benign_coding_dataset.py
- scripts/generate_malicious_coding_dataset.py
- scripts/train_intent_classifier_v3.py
- injectionbench/datasets/benign/coding_requests.json (300 examples)
- injectionbench/datasets/attacks/malicious_coding.json (150 examples)
- tests/test_regression.py (10 tests)
- tests/test_malicious_coding.py (12 tests)

## [0.4.0] - 2025-06-17

### Added
- check_batch() — semantic layer batches all inputs in one model.encode() call
- acheck() and acheck_batch() — async support via run_in_executor
- history parameter on check()/acheck() — last 3 turns prepended to intent classifier
- log_mode — privacy-safe JSONL audit logging (sha256 hash only, raw text never logged)
- Callback hooks: on_block, on_flag, on_review, on_allow, on_error

## [0.3.0] - 2025-06-15

### Fixed
- Data files moved inside package (promptgate/data/, injectionbench/datasets/) — pip install now ships all patterns and embeddings
- Path resolution fixed: parents[2] -> parents[1] in all detectors
- intent.py model resolution rewritten: 3-tier fallback (local -> cache -> HF Hub auto-download)
- HF Hub repo casing fixed: SrivathsanVijayaraghavan -> srivathsan-vijayaraghavan
- Stale global pip registration removed (old 0.1.0 from Desktop path)

### Added
- MIT LICENSE
- .gitignore (models/, __pycache__/, dist/, results/*.json)
- HuggingFace Hub model hosting (auto-download on first use, ~267MB)
- Package renamed to promptgate-llm (original name taken on PyPI)

## [0.2.0] - 2025-06-12

### Added
- SemanticDetector: sentence-transformers/all-MiniLM-L6-v2, 77 known attack embeddings
- 12-word sliding window with 4-word overlap for long input handling
- InjectionBench benchmarking framework (dataset loader, mutator, runner, scorer, reporter)
- CLI: python -m injectionbench run --source huggingface|manual|combined
- Fine-tuned DistilBERT intent classifier (F1 INJECTION 0.97, accuracy 0.98)
- Detection rate: 15.2% (rule+semantic) -> 98.3% (full pipeline)
- signals_checked expanded to 3 entries (rule_based, semantic, intent)

## [0.1.0] - 2025-06-10

### Added
- Three-layer detection pipeline (InputParser, RuleBasedDetector, Aggregator, Scorer, Policy, ResponseBuilder)
- 191 patterns across 5 files (direct_injection, jailbreaks, system_override, social_engineering, encoding_tricks)
- Pattern format: # signal: headers map patterns to signal types
- Response always exactly 7 keys: decision, confidence, risk_level, threat_categories, signals, signals_checked, message
- Signal accumulation scoring: score = min(1.0, sum of severities)
- Policy thresholds: 0.00-0.30 ALLOW, 0.30-0.55 FLAG, 0.55-0.75 REVIEW, 0.75-1.00 BLOCK
- Configurable thresholds per deployment
- Graceful degradation when optional dependencies absent

## Tested Dependency Versions (0.6.0)

Verified working against these versions on fresh install (June 2026):

| Package | Version |
|---------|---------|
| transformers | 5.12.1 |
| datasets | 5.0.0 |
| huggingface_hub | 1.16.1 |
| accelerate | 1.14.0 |
| sentence-transformers | 5.6.0 |
| fastapi | 0.138.0 |
| langchain-core | 1.2.17 |
| openai | (install separately via [openai]) |

Note: pyproject.toml specifies lower bounds only. These are the versions
resolved by pip at time of 0.6.0 publication and verified to work correctly.