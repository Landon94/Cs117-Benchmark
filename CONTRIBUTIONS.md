# CS117 Team 2 contributions

## Andreas Nielsen

- Implemented and tested the shared-class mAP evaluator in `src/evaluation.py` and `tests/test_evaluation.py`, including bounding-box overlap and confidence-ranked detection scoring (`fc90b9c`, `7023505`).
- Updated `src/bdd100k.py` to handle the legacy annotation format, added a regression test, and adapted the Colab notebook to run both pretrained detectors against the shared archives (`c77bd66`).
- Committed the original held-out benchmark outputs, `results/yolo11m_test.json` and `results/rtdetr_l_test.json`, and the check-in slides and PDF (`410b87a`).
- Collaborated with the full team on slide content and review, and took on additional work creating slides for the final deck. Prepared the speaking script and Q&A study guide.

## Landon Karkut

- Set up the BDD100K dataset loader in `src/dataset.py` and fixed ZIP handling so macOS metadata entries did not interfere with loading the data (`6c1eac1`, `e7f09bf`).
- Added the final experiment notebook and documented the setup and results in `README.md`. Committed the December 3 T4 run, including model metrics, predictions, training logs, and presentation figures under `results/20261203T172202031531Z_Tesla_T4/` (`0247632`, `67da94a`, `fc88322`).
- Shared slide preparation and review with the full team. Presented slides 5–8: the main accuracy and latency comparison, extra results, and the nighttime and daytime detection examples.

## Caleb Vergene

- Added subset preparation and loading for BDD100K and integrated the prepared subset into the benchmark runner in `src/run_checkin.py` (`f3729e6`, `8f85897`).
- Integrated the pretrained YOLO11m and RT-DETR-L baseline runs into `notebooks/benchmark.ipynb` and repaired the shared-class import and duplicate evaluator definition in `src/evaluation.py` (`a0d0136`, `35afd74`).
- Shared slide preparation and review with the full team. Presented slide 1 and co-presented slide 2 with Yilay, introducing the team and its research question.

## Yilay Firstenberg

- Added the check-in benchmark workflow in `src/run_checkin.py` to run a detector on a selected BDD100K subset and save measured results and predictions (`a3d7713`).
- Documented how to reproduce the baseline in `docs/checkin_runbook.md`, added the check-in dependencies, and added tests in `tests/test_run_checkin.py` for result writing and rejection of placeholder scores (`a3d7713`).
- Shared slide preparation and review with the full team. Co-presented slide 2 with Caleb and presented slides 3–4, covering the dataset, baseline, and evaluation pipeline.
