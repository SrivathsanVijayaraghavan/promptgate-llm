# Changelog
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