# The Speed–Accuracy Trade-off in Driving-Scene Object Detection

CS 117 Computer Vision — Team 2: Andreas Nielsen, Landon Karkut, Caleb Vergene, Yilay Firstenberg

## Summary

We investigate the trade-off between object detection accuracy and inference latency by comparing YOLO11m and RT-DETR-L on driving scenes from BDD100K using a common evaluation pipeline. On 1,000 held-out images, the COCO-pretrained RT-DETR-L achieved 22.68% mAP@0.5:0.95 versus 20.56% for YOLO11m, an improvement of 2.12 percentage points, but required 39.88 ms/image rather than 13.01 ms/image on a Tesla T4 (3.06× the inference time). We also investigate the effects of lighting conditions, GPU hardware, and optional domain-specific fine-tuning, and visualize detection failures.

## Code map

| Path | What it does |
| --- | --- |
| `notebooks/benchmark.ipynb` | Main Colab notebook: pretrained evaluation, optional 10-epoch fine-tuning, hardware and lighting comparisons, example inputs, failure analysis, and result exports. |
| `src/bdd100k.py` | Parses BDD100K annotations, maps eight shared categories, and extracts reproducible image subsets from archives. |
| `src/dataset.py` | Loads the experiment configuration, prepared dataset splits, images, and corresponding annotations. |
| `src/prepare_subset.py` | Builds a shared BDD100K subset archive and split manifests from the Kaggle dataset. |
| `src/inference.py` | Loads pretrained detectors, normalizes predictions, filters shared classes, and collects model inference times. |
| `src/evaluation.py` | Computes IoU, confidence-ranked matching, 101-point AP, and shared-class mAP@0.5:0.95. |
| `src/run_checkin.py` | Standalone command-line runner that evaluates a pretrained detector and saves measured metrics and predictions. |
| `configs/experiment.yaml` | Defines the random seed (42) and train, validation, and test split sizes. |
| `splits/` | Stores the image filenames used for the train, validation, and held-out test splits. |
| `tests/` | Unit tests for dataset loading, subset construction, prediction normalization, evaluation, and result writing. |
| `results/` | Stores measured experiment outputs and figures used to support reported results. |
| `docs/checkin_runbook.md` | Documents the original check-in evaluation workflow. |

The repository uses its existing layout, with the experiment notebook in `notebooks/` and supporting Python modules in `src/`. Individual contributions are documented separately in `CONTRIBUTIONS.md`.

## Borrowed code, models, and data

| External resource | How it was used |
| --- | --- |
| [Ultralytics repository](https://github.com/ultralytics/ultralytics) and [documentation](https://docs.ultralytics.com/) | External Python package for model loading, inference, training, and reported inference timing. We use its API rather than copy its model implementation into `src/`. |
| [YOLO11](https://docs.ultralytics.com/models/yolo11/) | COCO-pretrained `yolo11m.pt` detector, used as the accuracy and latency baseline and as initialization for optional fine-tuning. |
| [RT-DETR](https://docs.ultralytics.com/models/rtdetr/) ([original repository](https://github.com/lyuwenyu/RT-DETR)) | COCO-pretrained `rtdetr-l.pt` detector, used for comparison and optional fine-tuning through Ultralytics. |
| [COCO](https://cocodataset.org/) | Original 80-class pretraining dataset for both supplied checkpoints; COCO labels are mapped to the eight shared BDD100K categories for evaluation. |
| [BDD100K](https://www.bdd100k.com/) ([dataset repository](https://github.com/bdd100k/bdd100k)) | Source of driving images, bounding boxes, and time-of-day attributes used for evaluation and fine-tuning. |
| [BDD100K Kaggle distribution](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k) | Alternative archive source used by `src/prepare_subset.py` to construct the shared subset. |
| [Shared project data (Google Drive)](https://drive.google.com/drive/folders/1cM8FmG6RakbLA4HHjoefU92heOVTFqn3?usp=drive_link) | Team-provided dataset archives and, if shared, saved fine-tuned checkpoints and training histories. |
| [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/), [PyYAML](https://pyyaml.org/), [ijson](https://github.com/ICRAR/ijson), [Matplotlib](https://matplotlib.org/), [Pandas](https://pandas.pydata.org/), and [Pillow](https://python-pillow.org/) | External dependencies for model execution, data processing, configuration parsing, visualization, and output tables. |
| [Google Colab](https://colab.research.google.com/) | GPU runtime and Google Drive integration for the main notebook. |
| [ChatGPT](https://chatgpt.com/) (OpenAI) | Substantial assistance with `notebooks/benchmark.ipynb`, including training configuration, plotting, failure-case selection/matching, optional-training control, and result export, as well as drafting this README. |
| ClaudeAI | Substantial assistance with all code under `src/`|

The model architectures and training implementation are supplied by Ultralytics; our project implements the dataset adaptation, evaluation and comparison workflow around them. No vendored external model source is present in the supplied repository. Any additional copied starter code, tutorials, AI-generated functions in other modules, or fork ancestry should also be credited here if used by the team.

## Setup and experiments

### 1. Clone the repository and install dependencies

For the complete experiment workflow, use Google Colab. The notebook is available at [notebooks/benchmark.ipynb](notebooks/benchmark.ipynb) ([open in Colab](https://colab.research.google.com/github/Landon94/Cs117-Benchmark/blob/main/notebooks/benchmark.ipynb)). Select **Runtime → Change runtime type → T4 GPU** for the main comparison. An A100 is recommended for optional training or the hardware comparison when available.

Section 1 of the notebook automatically clones the repository to the Colab runtime (or pulls updates if already cloned) and installs dependencies using `requirements-checkin.txt`, which includes `requirements.txt` and Ultralytics.

To clone manually or use the standalone evaluation scripts locally, run:

```bash
git clone https://github.com/Landon94/Cs117-Benchmark.git
cd Cs117-Benchmark
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-checkin.txt
```

On Windows PowerShell, activate the environment using `.venv\Scripts\Activate.ps1` instead. A compatible PyTorch/CUDA installation is needed for local GPU execution. The main notebook uses Colab-specific Drive mounting; the standalone scripts can use ordinary local file paths.

### 2. Set up the dataset in Google Drive

Use the [shared BDD100K project folder](https://drive.google.com/drive/folders/1cM8FmG6RakbLA4HHjoefU92heOVTFqn3?usp=drive_link). Open the folder, then add a shortcut to **My Drive**, or download its contents and upload them to your own Drive.

**Important:** the notebook expects a folder or working shortcut named exactly `BDD100K_Project` directly under the root of **My Drive**. Do not place it inside another folder. If the shared folder has a different name, rename the shortcut or create the expected folder structure. A folder appearing only under **Shared with me** is not sufficient for the notebook's path.

The following archive layout is supported (keep archives zipped):

```text
My Drive/
└── BDD100K_Project/
    ├── bdd100k_data/
    │   ├── images.zip
    │   └── labels.zip
    └── weights/                      # Optional: existing fine-tuned weights
        ├── yolo11m.pt
        ├── rtdetr-l.pt
        ├── YOLO11m_results.csv        # Optional training history
        └── RT-DETR-L_results.csv     # Optional training history
```

Alternatively, place the prepared subset archive directly inside the project folder:

```text
My Drive/
└── BDD100K_Project/
    ├── bdd100k_subset.zip
    └── weights/                      # Optional, same layout as above
```

The notebook prefers `bdd100k_subset.zip` when present; otherwise it uses the separate image and label archives. It mounts Drive and extracts the necessary data automatically. Pretrained checkpoints are downloaded automatically by Ultralytics, so no manually supplied weights are required for the baseline.

Large-file sources and sizes:

| File | Download source | Size |
| --- | --- | --- |
| `images.zip` and `labels.zip` | [Shared Drive folder](https://drive.google.com/drive/folders/1cM8FmG6RakbLA4HHjoefU92heOVTFqn3?usp=drive_link) | Exact archive sizes to be verified in Drive |
| `bdd100k_subset.zip` (alternative) | Shared Drive, if provided, or generated using the command below | Approximately 440 MB according to the original project setup |
| `yolo11m.pt` (pretrained) | [Ultralytics assets](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m.pt) | Approximately 38.8 MB in the saved notebook download log |
| `rtdetr-l.pt` (pretrained) | [Ultralytics assets](https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-l.pt) | Approximately 63.4 MB in the saved notebook download log |
| Fine-tuned `weights/yolo11m.pt` and `weights/rtdetr-l.pt` | Shared Drive `weights/` if available, or generated by notebook section 3 | Exact checkpoint sizes to be verified in Drive |

If the shared subset is unavailable, the original subset preparation workflow is:

```bash
mkdir -p data
curl -L -o data/solesensei_bdd100k.zip \
  https://www.kaggle.com/api/v1/datasets/download/solesensei/solesensei_bdd100k
python -m src.prepare_subset data/solesensei_bdd100k.zip
```

This requires downloading the full Kaggle archive (approximately 7.6 GB according to the original project setup). The script creates `data/bdd100k_subset.zip` and regenerates the split lists. Upload the resulting archive to `My Drive/BDD100K_Project/` if using Colab. Do not regenerate or mix manifests when attempting to reproduce a specific historical result.

### 3. Run the benchmark notebook

Open `notebooks/benchmark.ipynb`, select a GPU runtime, and set the following configuration in section 1:

```python
RUN_FINETUNING = False
```

Choose **Runtime → Run all** and authorize Drive access when prompted. This skips training and training-data preparation, evaluates the pretrained models, optionally evaluates a complete pair of saved fine-tuned checkpoints, and runs the lighting analysis, example-input figures, failure visualizations, and result export.

The dataset configuration uses 5,000 training images and 1,000 development validation images from the official BDD100K train split, and 1,000 held-out test images from the official validation split. The prepared subset uses the repository's fixed manifests. The separate-archive notebook path regenerates the test selection using seed 42; the actual evaluated image names are saved for each run. The latter can differ from the check-in manifest, so compare manifests before comparing scores from different runs.

Both pretrained models predict 80 COCO classes; predictions are filtered to the eight shared categories: person, bicycle, car, motorcycle, bus, train, truck, and traffic light. BDD100K `bike` and `motor` labels are mapped to `bicycle` and `motorcycle`. Rider and traffic sign are excluded from scoring. Models use 640-pixel inference, one image per prediction call, confidence 0.001, and at most 100 detections; notebook benchmarks use three warm-up images. The evaluator computes shared-class 101-point AP averaged over IoU thresholds 0.50 through 0.95 in steps of 0.05 (not the full official COCOeval implementation). Mean inference latency excludes image loading, preprocessing and postprocessing.

### 4. Quick run (target: under 10 minutes)

Keep `RUN_FINETUNING = False`. In section 1's dataset setup cell, uncomment the existing optional quick-demonstration line immediately after `test = load_samples("test")`:

```python
test = [test[i] for i in np.random.default_rng(config["dataset"]["seed"]).choice(len(test), size=min(60, len(test)), replace=False)]
```

Then run the notebook top to bottom. This limits inference and evaluation to 60 reproducibly selected test images, without changing the original dataset loader or training configuration. It demonstrates the same evaluation, lighting analysis, and failure-visualization workflow. It does **not** reproduce the full 1,000-image mAP, exact failure cases, or comparable full-test latency figures. The historical device chart remains historical even in quick mode.

This quick version is intended to take less than 10 minutes on a GPU once data and dependencies are available. Initial downloads, Drive extraction, and optional saved-checkpoint evaluation may add time; the total fresh-runtime duration has not been verified. To run pretrained experiments only, use a project folder without a complete pair of fine-tuned checkpoints (do not delete existing weights). The full test run uses the default commented-out subset line.

### 5. Full experiments and optional fine-tuning

| Experiment | Notebook section | How to run |
| --- | --- | --- |
| Pretrained benchmark | 1–2 | Leave `RUN_FINETUNING = False` and the quick-subset line commented out. Run setup and the pretrained baseline. |
| Fine-tuning | 3 | Set `RUN_FINETUNING = True` and run sections 1–3 on a GPU. Both models train for 10 epochs; best checkpoints and training histories are saved in Drive. |
| Fine-tuned evaluation | 4–5 | Run sections 1–2 and 4–5 with a complete pair of fine-tuned checkpoints. Training is not required again. |
| Hardware comparison | 6 | Run sections 1–5 on a T4 and A100 separately with training disabled and matching test manifests and checkpoints. Update the historical `device_results` dictionary using saved measurements from the intended model variant and rerun section 6 to plot. The existing dictionary reproduces the historical figure, not a new cross-device benchmark. |
| Day vs. night | 6b | Run sections 1–2 and 6b. The analysis reuses pretrained predictions and BDD100K time-of-day labels. |
| Example inputs and pipeline | 7–8 | Run section 1, then sections 7–8 to generate presentation figures. |
| Failure cases | 9 | Run sections 1–2, section 4 if weights are available, and sections 7 and 9. The analysis scans up to 60 test images using cached predictions, confidence ≥ 0.25 and IoU ≥ 0.50. It prefers fine-tuned predictions when available and otherwise uses pretrained predictions. |
| Final table and export | 10 | Run after the desired experiments, or use Run all. Saves the comparison table and copies all run outputs to Drive. |

For the full workflow, `Run all` is the simplest option. Training takes substantially longer than inference-only evaluation. Use a GPU for training; the notebook saves trained weights to `My Drive/BDD100K_Project/weights/` for reuse on another runtime. The exact speed depends on hardware.

### 6. Reproduce the original check-in / presentation baseline with the CLI

The baseline numbers on presentation slides 3 and 5 were saved by `src/run_checkin.py`, not by the later notebook run. To reproduce that specific experiment, use the committed `splits/test.txt` from a fresh clone and the original separate archives. Do this before running the separate-archive notebook path, which regenerates that manifest. On a T4 Colab runtime, after section 1 has installed dependencies and mounted Drive, run these commands from the repository root (in a Colab cell, prefix each command with `!` or use `%%bash`). Locally, replace the `DATA` path with your downloaded archive directory.

```bash
DATA=/content/drive/MyDrive/BDD100K_Project/bdd100k_data

python -m src.run_checkin --images "$DATA/images.zip" --labels "$DATA/labels.zip" \
  --split val --manifest splits/test.txt --model yolo11m.pt --device 0 \
  --output results/reproduced/yolo11m_test.json \
  --predictions-output results/reproduced/yolo11m_test_predictions.json

python -m src.run_checkin --images "$DATA/images.zip" --labels "$DATA/labels.zip" \
  --split val --manifest splits/test.txt --model rtdetr-l.pt --device 0 \
  --output results/reproduced/rtdetr_l_test.json \
  --predictions-output results/reproduced/rtdetr_l_test_predictions.json
```

Use `--device cpu` for CPU testing; do not compare its latency directly with T4 measurements. The commands save to `results/reproduced/` to preserve the original historical JSON files. Exact inference times can vary even on the same GPU model.

Optional CLI smoke test (uses a separate 60-image manifest):

```bash
python -m src.run_checkin --images "$DATA/images.zip" --labels "$DATA/labels.zip" \
  --split val --count 60 --seed 42 --manifest results/quick_manifest.txt \
  --model yolo11m.pt --device 0 --output results/quick_yolo11m.json \
  --predictions-output results/quick_yolo11m_predictions.json
```

To run repository unit tests without running the full model benchmark:

```bash
python -m unittest discover -s tests
```

## Results

### Main presentation results (pretrained models)

The original check-in measurements used for slides 3 and 5 are saved in the repository. Both models were evaluated on 1,000 held-out driving images using the same shared-class metric.

| Model | mAP@0.5:0.95 | Mean inference latency (T4) |
| --- | ---: | ---: |
| YOLO11m (baseline) | 20.56% | 13.01 ms/image |
| RT-DETR-L | 22.68% | 39.88 ms/image |

RT-DETR-L improved mAP by 2.12 percentage points but required 3.06 times the inference time of YOLO11m. This is a model-level comparison, not a measurement of end-to-end autonomous driving latency.

### Result-to-code traceability

The commands in Setup and experiments, step 6, reproduce the original baseline; the remaining rows refer to labeled sections of `notebooks/benchmark.ipynb`. The notebook saves each run to `results/<run_id>/` and mirrors that directory to `My Drive/BDD100K_Project/results/<run_id>/` in section 10. The recorded December 3 run in the supplied notebook is `20261203T172202031531Z_Tesla_T4`. In the table, `<run_id>` refers to the relevant saved run, not a literal folder name.

| Result | Produced by | Saved output |
| --- | --- | --- |
| Slides 3 and 5: YOLO11m baseline — 20.56% mAP, 13.01 ms/image | Step 6, `python -m src.run_checkin` with `--model yolo11m.pt` | [`results/yolo11m_test.json`](results/yolo11m_test.json); rerun outputs under `results/reproduced/` |
| Slide 5: RT-DETR-L — 22.68% mAP, 39.88 ms/image | Step 6, `python -m src.run_checkin` with `--model rtdetr-l.pt` | [`results/rtdetr_l_test.json`](results/rtdetr_l_test.json); rerun outputs under `results/reproduced/` |
| Slide 5: 2.12-point gain and 3.06× inference latency | Calculate difference in mAP (×100) and ratio of mean latency from the two original JSON files | `results/yolo11m_test.json`, `results/rtdetr_l_test.json` |
| Slide 2: day, night, and dusk example inputs | `notebooks/benchmark.ipynb`, section 7 | `results/<run_id>/figures/01_input_examples.png`, `input_examples.json` |
| Slide 3: dataset split sizes (5,000/1,000/1,000) | `configs/experiment.yaml`, `splits/*.txt`; notebook sections 1 and 7 | Committed config and split lists; `results/<run_id>/test_manifest.txt`, `run_config.json` |
| Slide 4: pipeline illustration | `notebooks/benchmark.ipynb`, section 8 (expanded pipeline diagram) | `results/<run_id>/figures/02_pipeline.png` |
| Slide 6: day vs. night mAP — YOLO 0.276/0.152; RT-DETR 0.351/0.174 | `notebooks/benchmark.ipynb`, section 6b (pretrained) | `results/<run_id>/day_night_results.json`, `lighting_metadata.json`, per-model lighting metrics, `figures/day_night.png` |
| Slide 6: latency across T4 and A100 — YOLO 14.82/11.44 ms; RT-DETR 42.90/22.31 ms | `notebooks/benchmark.ipynb`, section 6 (historical values); new measurements via sections 1–5 on both GPUs | `results/<run_id>/historical_device_results.json`, `figures/historical_device_comparison.png`; original per-device measurement files should also be retained |
| Slide 7: nighttime failure — YOLO 1/8 matched; RT-DETR 5/8 matched, 10 unmatched | `notebooks/benchmark.ipynb`, section 9 (saved fine-tuned weights in the recorded run) | `results/<run_id>/figures/05_nighttime_failure.png`, `failure_examples.json`, `failure_scan.json` |
| Slide 8: daytime failure — YOLO 3/7 matched; RT-DETR 7/7 matched, 29 unmatched | `notebooks/benchmark.ipynb`, section 9 (saved fine-tuned weights in the recorded run) | `results/<run_id>/figures/03_failure_1.png` in the recorded run, `failure_examples.json`, `failure_scan.json` |
| Supplemental: training history and fine-tuned comparison | `notebooks/benchmark.ipynb`, sections 3–5 and 10 | `results/<run_id>/YOLO11m_training.csv`, `RT-DETR-L_training.csv`, `figures/training_validation.png`, `figures/pretrained_vs_finetuned.png`, `test_results.csv` |

For all notebook benchmarks, the saved `pretrained_<model>_metrics.json` / `finetuned_<model>_metrics.json`, corresponding prediction JSON files, `test_ground_truth.json`, `test_manifest.txt` and `run_config.json` provide the underlying data and configuration. Section 10 exports `test_results.csv` with the accuracy and latency comparison.

### Interpretation and limitations

The recorded December 3 notebook run used the separate-archive test selection and reports different pretrained scores (YOLO11m 22.03%, RT-DETR-L 25.08%) than the original check-in/presentation baseline. Its fine-tuned scores are 19.56% and 28.22%, respectively. These are separate measurements and should not be substituted for the original baseline. The hardware plot contains manually recorded historical values rather than measurements recomputed by plotting the chart; original device-run outputs and checkpoint provenance are needed to verify those values independently.

Both pretrained models performed worse on the nighttime subset. The selected qualitative examples show missed objects and unmatched predictions; they do not establish dataset-wide false-positive rates or isolate the effects of occlusion, lighting or object size. In the recorded notebook run, failure figures use fine-tuned weights while the main presentation baseline uses pretrained weights. Reproducing the exact failure cases therefore requires the same saved checkpoints, image selection, and software settings.

### Saving and verifying submission outputs

After running section 10, copy the relevant run directory or directories from `My Drive/BDD100K_Project/results/` into this repository's `results/` directory. Keep the original check-in JSON files as well. The supplied repository snapshot contains the original baseline JSON files and the executed notebook with displayed figures, but not the exported December 3 run directory, the original standalone prediction files, or separate raw device-run records. Those exports must be added to `results/` to complete the evidence trail. Do not overwrite historical results with a quick run. Large files should be shared through Drive rather than committed when they exceed GitHub's file limit.
