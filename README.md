# The Speed–Accuracy Trade-off in Driving-Scene Object Detection

CS 117 Computer Vision — Team 2: Andreas Nielsen, Landon Karkut, Caleb Vergene, Yilay Firstenberg

## Summary

We compare YOLO11m and RT-DETR-L on BDD100K driving scenes using a shared object-detection evaluation pipeline. In the final December 3 Tesla T4 run, pretrained RT-DETR-L scored 25.08% mAP@0.5:0.95 at 40.84 ms/image, and pretrained YOLO11m scored 22.03% at 13.09 ms/image. After fine-tuning, RT-DETR-L reached 28.22% mAP and YOLO11m reached 19.56% mAP on that run’s test selection.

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

The model architectures and training implementation are supplied by Ultralytics; our project implements the dataset adaptation, evaluation and comparison workflow around them. No vendored external model source is present in the supplied repository.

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

### Final results (December 3, Tesla T4)

The team reproduced the December 3 run. The [run directory](results/20261203T172202031531Z_Tesla_T4) contains the measured results, predictions, training logs, exported figures, [test manifest](results/20261203T172202031531Z_Tesla_T4/test_manifest.txt), and [run configuration](results/20261203T172202031531Z_Tesla_T4/run_config.json). The table below comes from the [exported test results](results/20261203T172202031531Z_Tesla_T4/test_results.csv).

| Model | Pretrained mAP@0.5:0.95 | Pretrained ms/image | Fine-tuned mAP@0.5:0.95 | Fine-tuned ms/image |
| --- | ---: | ---: | ---: | ---: |
| YOLO11m | 22.03% | 13.09 | 19.56% | 14.19 |
| RT-DETR-L | 25.08% | 40.84 | 28.22% | 42.86 |

### Presentation baseline

Slides 3 and 5 used the original check-in measurements on 1,000 held-out driving images. RT-DETR-L scored 22.68% mAP at 39.88 ms/image, and YOLO11m scored 20.56% at 13.01 ms/image. The original test selection and the December 3 selection have separate manifests.

### Result-to-code traceability

| Result | Produced by | Saved output |
| --- | --- | --- |
| Slide 2: Daylight, nighttime, and dusk examples | Notebook §7 | [Input examples](results/20261203T172202031531Z_Tesla_T4/figures/01_input_examples.png) |
| Slides 3 and 5: Original pretrained accuracy and latency | `src/run_checkin.py`, the two commands in Setup step 6 | [YOLO11m](results/yolo11m_test.json), [RT-DETR-L](results/rtdetr_l_test.json) |
| Slide 4: Evaluation pipeline | Notebook §8 | [Pipeline figure](results/20261203T172202031531Z_Tesla_T4/figures/02_pipeline.png) |
| Slide 6: Day vs. night accuracy | Notebook §6b | [Lighting results](results/20261203T172202031531Z_Tesla_T4/day_night_results.json), [chart](results/20261203T172202031531Z_Tesla_T4/figures/day_night.png) |
| Slide 6: T4 vs. A100 inference latency | Notebook §6 plots the recorded device values | [Device results](results/20261203T172202031531Z_Tesla_T4/historical_device_results.json), [chart](results/20261203T172202031531Z_Tesla_T4/figures/historical_device_comparison.png) |
| Slides 7 and 8: Nighttime and daytime detection failures | Notebook §9 | [Failure records](results/20261203T172202031531Z_Tesla_T4/failure_examples.json), [nighttime example](results/20261203T172202031531Z_Tesla_T4/figures/05_nighttime_failure.png), [daytime example](results/20261203T172202031531Z_Tesla_T4/figures/03_failure_1.png) |
| December 3 pretrained and fine-tuned accuracy and latency | Notebook §§1–5 and §10 | [Pretrained metrics](results/20261203T172202031531Z_Tesla_T4/pretrained_results.json), [fine-tuned metrics](results/20261203T172202031531Z_Tesla_T4/finetuned_results.json), [comparison table](results/20261203T172202031531Z_Tesla_T4/test_results.csv) |
| December 3 fine-tuning histories | Notebook §3 and §10 | [YOLO11m training log](results/20261203T172202031531Z_Tesla_T4/YOLO11m_training.csv), [RT-DETR-L training log](results/20261203T172202031531Z_Tesla_T4/RT-DETR-L_training.csv) |

Notebook references point to [`notebooks/benchmark.ipynb`](notebooks/benchmark.ipynb). Section 10 exports new runs to `results/<run_id>/` and mirrors them to the shared Drive.

Inference timings cover the model forward pass. The device chart plots saved historical values. The selected failure examples illustrate missed objects and unmatched predictions. The December 3 failure figures use fine-tuned weights, with their example selection recorded in the exported run.
