FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
STATS = ["mean", "std", "worst"]

COLUMNS = ["id", "diagnosis"] + [f"{f}_{s}" for s in STATS for f in FEATURES]