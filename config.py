"""Central configuration for TrustLens DR.

Every path, seed, image size, hyperparameter and experiment switch lives here,
so no other file needs a hard-coded path or a magic number.

Environment variables (all optional) override a few settings without editing
this file, which is handy on Kaggle notebooks:

* ``TRUSTLENS_DEBUG=1``      run on a stratified 200-image subset
* ``APTOS_DIR=/path``         use an existing APTOS copy instead of downloading
* ``APTOS_SOURCE=kaggle``     fetch APTOS with the Kaggle API instead of Hugging Face
* ``IDRID_DIR=/path``         use an existing IDRiD copy instead of Hugging Face
* ``USE_BEN_GRAHAM=0``        ablation switch for preprocessing step 4
* ``USE_CLASS_WEIGHTS=0``     ablation switch for class weights
"""

import os
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Copy ``KEY=value`` lines from a git-ignored ``.env`` file into the environment.

    This is how the Kaggle API token (``KAGGLE_API_TOKEN``) reaches kagglehub
    without ever being written into the code. Variables already set in the
    shell win over the file.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv(Path(__file__).resolve().parent / ".env")


def _env_flag(name: str, default: bool) -> bool:
    """Read a true/false switch from an environment variable."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"                 # API downloads land here (git-ignored)
PROCESSED_DIR = DATA_DIR / "processed"     # 224x224 PNGs (git-ignored)
SAMPLE_DIR = DATA_DIR / "sample"           # ~20 images kept in the repo
SPLITS_DIR = DATA_DIR / "splits"           # train/val/test id lists (kept in the repo)

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR = REPORTS_DIR / "logs"
RUNS_CSV = REPORTS_DIR / "runs.csv"
QUALITY_THRESHOLDS_JSON = REPORTS_DIR / "quality_thresholds.json"
EDA_SUMMARY_JSON = REPORTS_DIR / "eda_summary.json"

# Optional local copies (skip the API download when set)
APTOS_DIR_OVERRIDE = os.environ.get("APTOS_DIR")
IDRID_DIR_OVERRIDE = os.environ.get("IDRID_DIR")
KAGGLE_INPUT_APTOS = Path("/kaggle/input/aptos2019-blindness-detection")

# --------------------------------------------------------------------------
# Dataset sources (APIs)
# --------------------------------------------------------------------------
# APTOS: the Hugging Face mirror is an exact copy of the Kaggle competition files
# (train.csv + train_images/) and needs no account; the Kaggle API is the fallback
# for accounts that have joined the competition. Set APTOS_SOURCE=kaggle to force it.
APTOS_SOURCE = os.environ.get("APTOS_SOURCE", "huggingface")
APTOS_HF_REPO = "Tejaswini628/aptos-fundus-images"      # Hugging Face mirror of APTOS 2019
APTOS_COMPETITION = "aptos2019-blindness-detection"     # Kaggle competition slug
IDRID_HF_REPO = "amin-nejad/idrid-disease-grading"       # Hugging Face dataset mirror

# --------------------------------------------------------------------------
# Reproducibility and debug mode
# --------------------------------------------------------------------------
SEED = 42
DEBUG = _env_flag("TRUSTLENS_DEBUG", False)   # True: use a small subset to test code fast
DEBUG_SAMPLES = 200

# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------
NUM_CLASSES = 5
GRADE_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
REFERABLE_FROM_GRADE = 2   # grade >= 2 means "refer to a specialist"

# --------------------------------------------------------------------------
# Split (APTOS): 70 / 15 / 15, stratified by grade
# --------------------------------------------------------------------------
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
IMG_SIZE = 224                 # input size of EfficientNetB0 and MobileNetV2
CROP_THRESHOLD = 7             # grey level below which a pixel counts as black border
BEN_GRAHAM_SIGMA = 10          # Gaussian blur sigma for the Ben Graham lighting fix
USE_BEN_GRAHAM = _env_flag("USE_BEN_GRAHAM", True)    # ablation switch (E3)
USE_CLAHE = False              # optional alternative to Ben Graham (demo looks less grey)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
QUALITY_WORK_SIZE = 512        # quality metrics are measured at one fixed size
NUM_WORKERS = max(1, (os.cpu_count() or 2) - 1)       # processes for offline preprocessing
SAMPLE_PER_GRADE = 4           # 5 grades x 4 = 20 sample images in the repo

# --------------------------------------------------------------------------
# Image quality gate (thresholds are fitted on the training split, see quality.py)
# --------------------------------------------------------------------------
QUALITY_BLUR_PERCENTILE = 2         # reject if sharper than fewer than 2% of training images
QUALITY_DARK_PERCENTILE = 2         # reject if darker than 98% of training images
QUALITY_OVEREXPOSED_PERCENTILE = 98 # reject if more saturated than 98% of training images
QUALITY_OVEREXPOSED_LEVEL = 250     # a pixel above this grey level counts as saturated
QUALITY_MIN_RETINA_FRACTION = 0.30  # reject if the retina covers under 30% of the photo

# --------------------------------------------------------------------------
# Training (used by train.py)
# --------------------------------------------------------------------------
BATCH_SIZE = 32
SHUFFLE_BUFFER = 1000
USE_CLASS_WEIGHTS = _env_flag("USE_CLASS_WEIGHTS", True)   # ablation switch (E3)
LABEL_SMOOTHING = 0.1

HYPERPARAMS = {
    "baseline": {"lr": 1e-3, "epochs": 30, "dropout": 0.4, "mc_dropout": 0.3},
    "transfer_phase1": {"lr": 1e-3, "epochs": 5, "mc_dropout": 0.3},
    "transfer_phase2": {"lr": 1e-5, "epochs": 15, "unfreeze_last": 30},
    "idrid_finetune": {"lr": 1e-5, "epochs": 5},
}

# Deterministic TensorFlow ops (spec section 6). Set TRUSTLENS_DETERMINISTIC=0 only if a
# GPU op has no deterministic kernel; the run is then still seeded, just not bit-exact.
DETERMINISTIC = _env_flag("TRUSTLENS_DETERMINISTIC", True)
TIMING_IMAGES = 30                  # single-image predictions timed for ms/image
IDRID_FINETUNE_VAL_FRACTION = 0.15  # part of IDRiD train held out to monitor the fine-tune

EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_FACTOR = 0.3
REDUCE_LR_PATIENCE = 2
REDUCE_LR_MIN = 1e-7

# Augmentation strengths (train only)
AUG_ROTATION = 0.2
AUG_ZOOM = 0.1
AUG_BRIGHTNESS = 0.1
AUG_CONTRAST = 0.1

# --------------------------------------------------------------------------
# Uncertainty (MC Dropout)
# --------------------------------------------------------------------------
MC_PASSES = 20
UNCERTAINTY_KEEP_FRACTION = 0.85   # entropy threshold keeps 85% of validation images


def processed_dir(dataset: str, use_ben_graham: bool = None) -> Path:
    """Return the folder holding the processed PNGs of one dataset.

    Ben Graham and plain images live in separate folders, so the ablation
    study (E3) can use both without re-running preprocessing each time.
    """
    if use_ben_graham is None:
        use_ben_graham = USE_BEN_GRAHAM
    variant = "bengraham" if use_ben_graham else "plain"
    return PROCESSED_DIR / f"{dataset}_{variant}"


def ensure_dirs() -> None:
    """Create every output folder the pipeline writes into."""
    for folder in (RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, SPLITS_DIR,
                   MODELS_DIR, FIGURES_DIR, LOGS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
