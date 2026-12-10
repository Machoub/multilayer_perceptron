from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
STATS = ["mean", "SE", "worst"]

COLUMNS = ["id", "diagnosis"] + [f"{f}_{s}" for s in STATS for f in FEATURES]