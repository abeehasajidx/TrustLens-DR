# TrustLens DR

**A diabetic retinopathy grader that knows when not to answer.**

TrustLens DR grades diabetic retinopathy (DR) from a retina (fundus) photo into 5 severity levels, rejects poor-quality photos, refuses to answer when it is uncertain, and shows where it looked (Grad-CAM). Built with TensorFlow/Keras for **CS455L Deep Learning Lab**, NASTP Institute of IT (Instructor: Lec. M. Haseeb).

> Research prototype. Not a medical device.

## Team

| Member | Reg. ID | Role | Owns |
|---|---|---|---|
| Arooba Asim | F2024CS006 | Data engineer | `config.py`, `src/download.py`, `src/data.py`, `src/preprocess.py`, `src/eda.py`, `src/quality.py`, `scripts/download_data.sh` |
| Kinza Waqar | F2024CS001 | Transfer-learning lead | `src/models.py` (EfficientNet, regression), `src/train.py`, `src/thresholds.py`, Kaggle notebook |
| Insha Nadeem | F2024CS003 | Baseline + lightweight models | `src/models.py` (baseline, MobileNetV2, MCDropout), `src/export_tflite.py` |
| Abeeha Sajid | F2024CS050 | Evaluation + demo | `src/evaluate.py`, `src/uncertainty.py`, `src/gradcam.py`, `src/predict.py`, `app.py` |

## The 5 grades

| Grade | Name | Referable? |
|---|---|---|
| 0 | No DR | No |
| 1 | Mild NPDR | No |
| 2 | Moderate NPDR | Yes |
| 3 | Severe NPDR | Yes |
| 4 | Proliferative DR | Yes |

## Setup (macOS / Linux, Python 3.11)

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import tensorflow as tf; print(tf.__version__)"
```

### Data access (through APIs, no manual download)

`bash scripts/download_data.sh` fetches both datasets; nobody needs to download anything by hand.

| Dataset | Original source | Fetched from | Account needed |
|---|---|---|---|
| APTOS 2019 Blindness Detection (3,662 labelled images) | [Kaggle competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (Asia Pacific Tele-Ophthalmology Society) | Hugging Face copy [`Tejaswini628/aptos-fundus-images`](https://huggingface.co/datasets/Tejaswini628/aptos-fundus-images) of the competition's `train.csv` + `train_images/` | No |
| IDRiD, B. Disease Grading (413 train / 103 test) | [IEEE DataPort](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid), Porwal et al. 2018 | Hugging Face mirror [`amin-nejad/idrid-disease-grading`](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading) (CC-BY-4.0) | No |

* **Kaggle API instead of the mirror:** set `APTOS_SOURCE=kaggle`, copy `.env.example` to `.env` and put your token in `KAGGLE_API_TOKEN`. Your account must have joined the competition (Kaggle asks for verification). The Kaggle API is also tried automatically if the mirror is unreachable.
* **Kaggle notebook:** with the APTOS competition attached, `/kaggle/input/aptos2019-blindness-detection` is used directly.
* **Local copy:** set `APTOS_DIR=/path/to/aptos` or `IDRID_DIR=/path/to/idrid`.
* **About APTOS:** on our course lecturer's instruction we did not register for the Kaggle competition or accept its rules; the data comes from the Hugging Face copy above and is used only for this non-commercial course project. It is cited as the APTOS 2019 dataset (Kaggle) together with the Hugging Face copy.
* **No APTOS images in this repository:** `data/sample/` holds 20 IDRiD photos (CC BY 4.0), and EDA figures that show APTOS photos are kept out of git (see `.gitignore`). Only charts, the split file and the thresholds are committed.

The repo itself holds only `data/sample/` (20 IDRiD images) and the split files in `data/splits/`.

## Run order

```bash
bash scripts/download_data.sh          # fetch APTOS + IDRiD through the APIs
python -m src.preprocess               # crop, resize, mask, Ben Graham → data/processed/
python -m src.eda                      # data-quality plots → reports/figures/
python -m src.quality                  # fit quality-gate thresholds on the training split
python -m src.train --model baseline
python -m src.train --model mobilenet
python -m src.train --model efficientnet
python -m src.train --model efficientnet --head regression        # M3-R; tunes cut-offs on validation
python -m src.train --model efficientnet --no-ben-graham --no-class-weights   # E3-A ablation
python -m src.train --model efficientnet --no-class-weights                   # E3-B
python -m src.train --model efficientnet --no-ben-graham                      # E3-C
python -m src.train --model efficientnet --finetune-idrid           # E4: 5-epoch fine-tune on IDRiD train
python -m src.train --plot-only                                     # learning curves for every run
python -m src.evaluate --all
python -m src.uncertainty
python -m src.export_tflite
python app.py
```

Set `TRUSTLENS_DEBUG=1` to run any step on a stratified 200-image subset.

Long runs (M3, M3-R, E3, E4) can go to a Kaggle GPU with `notebooks/02_train_kaggle.ipynb`. Every run appends a row to `reports/runs.csv` (parameters, training time, ms per image, validation QWK), logs its epochs to `reports/logs/<run>.csv` and keeps its best weights in `models/<run>.weights.h5`.

## Results

All numbers are on the saved APTOS test split (453 images, used once) unless marked IDRiD. Per-image times are on a 2019 MacBook Pro CPU (Intel i7-9750H). Full tables: `reports/evaluation/test_metrics.csv`, per-grade tables in `reports/evaluation/per_grade_*.csv`.

### E1–E3: models on APTOS test

| Model | Params | QWK | Accuracy | Macro-F1 | Referable sens. / spec. | Referable AUC | Size (MB) | ms / image |
|---|---|---|---|---|---|---|---|---|
| M1 CNN from scratch | 423,877 | 0.605 | 57.6% | 0.371 | 0.323 / 0.996 | 0.925 | 1.77 | 18.9 |
| M2 MobileNetV2 | 2,269,509 | 0.748 | 61.8% | 0.511 | 0.587 / 0.976 | 0.947 | 9.52 | 38.9 |
| **M3 EfficientNetB0** | 4,061,096 | **0.807** | 69.8% | 0.514 | 0.821 / 0.905 | 0.960 | 16.88 | 57.1 |
| M3-R regression head | 4,055,972 | 0.805 | 64.5% | 0.415 | 0.876 / 0.889 | 0.949 | 16.86 | 52.2 |
| M4 ensemble (M2 + M3) | 6,330,605 | 0.804 | 70.2% | 0.568 | 0.672 / 0.964 | 0.965 | 26.40 | 96.0 |
| M2 TFLite (dynamic range) | 2,269,509 | 0.749 | 64.2% | 0.511 | 0.567 / 0.980 | 0.949 | 2.51 | 496 (1 thread) |
| E3-A: no Graham, no class weights | 4,061,096 | 0.797 | 74.2% | 0.520 | 0.846 / 0.909 | 0.964 | 16.88 | 76.1 |
| E3-B: Graham, no class weights | 4,061,096 | 0.811 | 76.4% | 0.528 | 0.920 / 0.897 | 0.965 | 16.88 | 49.8 |
| E3-C: no Graham, class weights | 4,061,096 | 0.807 | 70.6% | 0.561 | 0.751 / 0.948 | 0.963 | 16.88 | 56.8 |

* **Transfer learning (RQ1):** +0.202 QWK for M3 and +0.143 for M2 over the CNN from scratch.
* **Regression head (RQ2):** no gain over softmax (0.805 vs 0.807), even though its tuned cut-offs lifted validation QWK from 0.689 to 0.799.
* **Ablation:** all EfficientNet runs fall within 0.014 QWK, which one seed per run cannot separate from noise. E3-B is best on test but was the worst of the four on validation.
* **TFLite:** 3.8× smaller with no QWK loss and 91% of predictions unchanged, but 496 ms per image on one CPU thread.

![Confusion matrices](reports/figures/confusion_matrices.png)
![Referable ROC](reports/figures/roc_referable.png)

### E4: another hospital (IDRiD test, 103 images, no retraining)

| Setting | QWK | Accuracy | Referable AUC |
|---|---|---|---|
| M3 on APTOS test (in-domain) | 0.807 | 69.8% | 0.960 |
| M3 on IDRiD test, no retraining | 0.512 | 40.8% | 0.862 |
| M3 fine-tuned 5 epochs on IDRiD train (24 s on a T4) | 0.524 | 39.8% | 0.863 |

QWK falls by 0.295 on a new hospital and camera (RQ3), and a 5-epoch fine-tune on 413 photos recovers almost none of it. Referable AUC holds up better (0.96 → 0.86) than the exact grade.

### E5: abstention with MC dropout (M3, 20 passes)

| Images kept | QWK | Accuracy | Referable sensitivity | QWK if the same number were referred at random |
|---|---|---|---|---|
| 100% (453) | 0.827 | 69.5% | 0.816 | 0.827 |
| 90% (408) | 0.851 | 73.5% | 0.841 | 0.827 |
| 80% (362) | 0.875 | 77.1% | 0.864 | 0.827 |
| 70% (317) | 0.879 | 79.5% | 0.876 | 0.827 |

By referring the 14% most uncertain test images (64 of 453) to a specialist, QWK rose from 0.827 to 0.861 (RQ4). The entropy threshold (1.372) was set to keep 85% of the validation split. Wrong answers are more uncertain than right ones: mean entropy 1.264 vs 0.947. Referring images at random leaves QWK unchanged, so the gain comes from the uncertainty estimate. Averaging 20 MC passes alone already lifts QWK from 0.807 (single pass) to 0.827.

![Risk-coverage curve](reports/figures/risk_coverage.png)

### Success measures (fixed on 18 Dec, before training)

| ID | Target | Result | Met? |
|---|---|---|---|
| S1 | QWK ≥ 0.85 | 0.807 (M3); 0.861 on the 86% of images it keeps | No |
| S2 | Referable sensitivity ≥ 0.90 at specificity ≥ 0.80 | 0.821 / 0.905 | Specificity only |
| S3 | Transfer gain ≥ 0.05 QWK | +0.202 | Yes |
| S4 | TFLite ≤ 5 MB, ≤ 100 ms, QWK loss ≤ 0.02 | 2.51 MB, 496 ms, no loss | 2 of 3 |
| S5 | QWK higher after abstaining on ~15% | 0.827 → 0.861 | Yes |
| S6 | IDRiD drop reported | −0.295 QWK | Reported |

### Grad-CAM and failure cases

`python -m src.evaluate --all` also writes `reports/figures/gradcam_grid.png` (two correct test predictions per grade) and `failure_cases.png` (the ten most confident mistakes). Both show APTOS photos, so they are kept out of git. For severe NPDR the heat sits on the exudates, as it should. For several other photos it sits on the optic disc or the image border, so the heatmaps are a check on the model, not proof that it found the lesions.

### Demo app

`python app.py`, then open http://127.0.0.1:7860. Pick a model (EfficientNetB0, MobileNetV2, the ensemble or the TFLite version), upload a photo or click an example, and get:
* the quality-gate result
* the grade with a probability bar for each of the 5 grades
* referable yes/no
* a green, amber or red uncertainty badge
* the Grad-CAM heatmap

On the six bundled examples:
* the healthy photo is graded 0
* the moderate photo is graded 2
* the proliferative photo is graded 3 (the IDRiD shift from E4)
* the borderline grade-1 photo is referred as uncertain
* the blurred and darkened copies are rejected with "retake photo"

Each photo takes about 2.5 s on the laptop CPU. TrustLens DR is a research prototype, not a medical device.
