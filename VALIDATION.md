# Validation record, v2

Executed 2026-12-16, Windows / Python 3.12. AI-assisted portfolio development.

- `python -m pytest -q`: **33 passed**.
- Real YuNet + SFace smoke test passed after the pose upgrade. A separate four-portrait augmentation experiment and its failure counts are in BENCHMARK.md. Camera access, liveness and Docker execution remain untested.
- Browser verification: multiple-file chooser accepted two public demo images; submission without the consent checkbox was rejected by the batch API. Successful multi-image enrollment is covered by API tests and the real-model evaluator. The user's camera was not accessed.
- CI runs tests without downloading heavy models; the RAG repo also provides a manual ONNX benchmark workflow.
- Prior v1 tests remain in the suite.
