"""Shared test fixtures: a tiny synthetic APTOS-like dataset, so tests need no download."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))            # make `import config` and `import src` work

import config  # noqa: E402


def make_fake_fundus(seed: int, width: int = 640, height: int = 480, grade: int = 0,
                     blur: bool = False, dark: bool = False) -> np.ndarray:
    """Draw a retina-like RGB image: orange disc on black, a bright optic disc, red 'lesions'."""
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    centre, radius = (width // 2, height // 2), int(min(width, height) * 0.48)
    cv2.circle(image, centre, radius, (200, 90, 40), thickness=-1)                # retina
    noise = rng.normal(0, 12, image.shape)
    image = np.clip(image + noise * (image > 0), 0, 255).astype(np.uint8)        # texture
    cv2.circle(image, (centre[0] + radius // 2, centre[1]), radius // 6, (250, 220, 150), -1)
    for _ in range(grade * 15):                                                    # lesions
        x = int(centre[0] + rng.uniform(-0.6, 0.6) * radius)
        y = int(centre[1] + rng.uniform(-0.6, 0.6) * radius)
        cv2.circle(image, (x, y), int(rng.integers(2, 6)), (120, 10, 10), -1)
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), 12)
    if dark:
        image = (image * 0.08).astype(np.uint8)
    return image


@pytest.fixture()
def fake_aptos(tmp_path, monkeypatch):
    """Create 50 synthetic photos (10 per grade) laid out like APTOS and point config at them."""
    root = tmp_path / "aptos"
    (root / "train_images").mkdir(parents=True)
    rows = []
    for i in range(50):
        grade = i % 5
        image = make_fake_fundus(i, width=int(600 + 20 * (i % 7)), grade=grade)
        image_id = f"img{i:03d}"
        cv2.imwrite(str(root / "train_images" / f"{image_id}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        rows.append({"id_code": image_id, "diagnosis": grade})
    # one exact duplicate (same photo, same grade) and one corrupt file
    dup = cv2.imread(str(root / "train_images" / "img000.png"))
    cv2.imwrite(str(root / "train_images" / "dup000.png"), dup)
    rows.append({"id_code": "dup000", "diagnosis": 0})
    (root / "train_images" / "broken.png").write_bytes(b"not an image")
    rows.append({"id_code": "broken", "diagnosis": 1})
    pd.DataFrame(rows).to_csv(root / "train.csv", index=False)

    out = tmp_path / "out"
    monkeypatch.setattr(config, "APTOS_DIR_OVERRIDE", str(root))
    monkeypatch.setattr(config, "PROCESSED_DIR", out / "processed")
    monkeypatch.setattr(config, "SPLITS_DIR", out / "splits")
    monkeypatch.setattr(config, "REPORTS_DIR", out / "reports")
    monkeypatch.setattr(config, "FIGURES_DIR", out / "reports" / "figures")
    monkeypatch.setattr(config, "QUALITY_THRESHOLDS_JSON", out / "reports" / "quality_thresholds.json")
    monkeypatch.setattr(config, "EDA_SUMMARY_JSON", out / "reports" / "eda_summary.json")
    monkeypatch.setattr(config, "NUM_WORKERS", 2)
    monkeypatch.setattr(config, "DEBUG", False)
    (out / "reports").mkdir(parents=True)
    return root
