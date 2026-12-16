# Validation record

Executed 2026-12-16, Windows, Python 3.12, OpenCV 4.14.0. Local portfolio prototype created with AI assistance.

- `python -m pytest -q`: **20 passed**. Unit/API tests use synthetic vectors and a fake inference engine, not identity recognition benchmarks.
- Real YuNet + SFace smoke run: extracted **128-dimensional** embedding; three brightness/compression variants of the same public-domain image produced `pending → pending → checked_in`; cosine scores were 0.9950, 0.9962 and 0.9926.
- Blank image produced HTTP **422**, as expected.
- This checks that model loading, face detection/alignment, embedding, matching and attendance integration run end-to-end. It does **not** demonstrate general identity accuracy, false acceptance rates, camera performance or liveness.
- Image: [NASA astronaut photograph distributed by scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut). Local test data was discarded with a temporary database. The image and derived embeddings are not committed.
- SFace SHA-256: `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`.
- YuNet SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
- Browser check: opened the dashboard, supplied a local test token and loaded the attendance table. Camera permission was not requested and the user's camera was not accessed.
- Docker configuration supplied, not executed.

FastAPI/Starlette emits an httpx TestClient deprecation warning; all local tests pass.
