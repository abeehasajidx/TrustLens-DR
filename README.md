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

* **APTOS 2019** is fetched with the Kaggle API (`kagglehub`). Create a token at kaggle.com → Settings → API, copy `.env.example` to `.env` and put it in `KAGGLE_API_TOKEN` (or save it to `~/.kaggle/access_token`), and accept the rules on the [competition page](https://www.kaggle.com/competitions/aptos2019-blindness-detection) once.
* **IDRiD (Disease Grading)** is fetched from its Hugging Face mirror with `huggingface_hub` (no token needed).
* On a Kaggle notebook with the APTOS competition attached, `/kaggle/input/aptos2019-blindness-detection` is used directly.
* To use a copy you already have, set `APTOS_DIR=/path/to/aptos` or `IDRID_DIR=/path/to/idrid`.

The repo itself holds only `data/sample/` (20 images) and the split files in `data/splits/`.

## Run order

```bash
bash scripts/download_data.sh          # fetch APTOS + IDRiD through the APIs
python -m src.preprocess               # crop, resize, mask, Ben Graham → data/processed/
python -m src.eda                      # data-quality plots → reports/figures/
python -m src.quality                  # fit quality-gate thresholds on the training split
python -m src.train --model baseline
python -m src.train --model mobilenet
python -m src.train --model efficientnet
python -m src.train --model efficientnet --head regression
python -m src.evaluate --all
python -m src.uncertainty
python -m src.export_tflite
python app.py
```

Set `TRUSTLENS_DEBUG=1` to run any step on a stratified 200-image subset.

## Results

_Filled in as runs finish (see `reports/runs.csv`)._
