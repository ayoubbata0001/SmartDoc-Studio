
import json
import time
from pathlib import Path

import cv2
import pandas as pd

from .enhancement import generate_edges
from .detection import detect_corners
from .evaluation import polygon_iou


dataset = json.loads(
    Path("data/smartdoc/prepared/annotations.json").read_text()
)

methods = [
    "standard",
    "sensitive",
    "clahe",
    "lab"
]

results = []

for item in dataset:

    image = cv2.imread(item["image"])

    if image is None:
        raise ValueError(f"Image illisible : {item['image']}")

    for method in methods:

        start = time.perf_counter()

        edges = generate_edges(image, method)

        corners = detect_corners(
            edges,
            min_area_ratio=0.07,
            close_kernel=15
        )

        duration = (time.perf_counter() - start) * 1000

        detected = corners is not None

        iou = (
            polygon_iou(corners, item["corners"])
            if detected else 0.0
        )

        results.append({
            "image": item["image"],
            "method": method,
            "iou": iou,
            "detected": detected,
            "success": iou >= 0.8,
            "time_ms": duration
        })


df = pd.DataFrame(results)

summary = df.groupby("method").agg(
    mean_iou=("iou", "mean"),
    detection_rate=("detected", "mean"),
    success_rate=("success", "mean"),
    time_ms=("time_ms", "mean")
)

summary = summary.sort_values(
    ["success_rate", "mean_iou"],
    ascending=False
)

output = Path("results/experiments_preprocessing")
output.mkdir(parents=True, exist_ok=True)

df.to_csv(output / "per_image.csv", index=False)
summary.to_csv(output / "comparison.csv")

print("\nCOMPARAISON DES METHODES\n")
print(summary.to_string())
