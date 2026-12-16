# Face pipeline benchmark, v2

Controlled same-photo augmentation experiment: four public-domain NASA portraits, three enrolled identities and one held-out identity. Not a population/field accuracy benchmark; test variations share a source photograph with enrollment.

Executed 2026-12-16. Three enrolled identities, one unknown identity, 32 transformed probes from four source portraits. Eight probes calibrate the threshold; 24 test probes are kept separate. Each enrolled identity has three transformed enrollment images.

| Test metric | Result |
|---|---:|
| Known probes | 18 |
| Unknown probes | 6 |
| Correct identification on known probes | 77.8% |
| False rejection on known probes | 22.2% |
| Wrong identity on known probes | 0.0% |
| False acceptance on unknown probes | 0.0% |
| Quality-rejected probes, including unknown | 6 |
| P50 / P95 inference ms | 185.85 / 255.82 |

Selected threshold: 0.5; ambiguity margin: 0.05. Threshold selection used calibration only; ties prefer 0.5. Six transformed test images fail the blur gate. The four known-person quality rejections count as false rejections, not successful recognition.

This tiny controlled experiment has shared source photos between enrollment and test. Zero false accepts over six unknown probes is not evidence of a zero population false-accept rate. It does not validate liveness, demographic performance or a deployment setting.

Reproduce: `python download_models.py`, `python prepare_demo.py`, then `python evaluate.py data/public-demo/manifest.json --output reports/public-demo.json`. Raw results and threshold sweep: `reports/public-demo.json`. Public image source attribution is in `prepare_demo.py` and the generated local manifest. Raw images and embeddings are excluded from Git.
