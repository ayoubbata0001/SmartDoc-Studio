
import json
import time
from itertools import product
from pathlib import Path

import pandas as pd

from .preprocessing import preprocess
from .detection import detect_corners
from .evaluation import polygon_iou


dataset = json.loads(
    Path("data/smartdoc/prepared/annotations.json").read_text()
)

area_thresholds = [0.10, 0.07, 0.05]
close_kernels = [5, 9, 15]

configurations = list(product(
    area_thresholds, close_kernels
))

results = []

for item in dataset:

    image, gray, blurred, edges = preprocess(item["image"])

    for area, kernel in configurations:

        start = time.perf_counter()

        corners = detect_corners(
            edges,
            min_area_ratio=area,
            close_kernel=kernel
        )

        duration = (time.perf_counter() - start) * 1000

        detected = corners is not None

        iou = (
            polygon_iou(corners, item["corners"])
            if detected else 0.0
        )

        results.append({
            "image": item["image"],
            "min_area": area,
            "close_kernel": kernel,
            "iou": iou,
            "detected": detected,
            "success": iou >= 0.8,
            "detection_time_ms": duration
        })

df = pd.DataFrame(results)

summary = df.groupby(
    ["min_area", "close_kernel"]
).agg(
    mean_iou=("iou", "mean"),
    detection_rate=("detected", "mean"),
    success_rate=("success", "mean"),
    detection_time_ms=("detection_time_ms", "mean")
).reset_index()

summary = summary.sort_values(
    ["success_rate", "mean_iou"],
    ascending=False
)

output = Path("results/experiments")
output.mkdir(parents=True, exist_ok=True)

df.to_csv(output / "per_image.csv", index=False)
summary.to_csv(output / "grid_search.csv", index=False)

print("\nRESULTATS DE LA GRID SEARCH\n")
print(summary.to_string(index=False))

print("\nMEILLEURE CONFIGURATION\n")
print(summary.iloc[0].to_string())
