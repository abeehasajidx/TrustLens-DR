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

_Filled in as runs finish (see `reports/runs.csv`)._
