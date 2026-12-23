
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .pipeline import process_document
from .correction import order_corners


def polygon_iou(predicted, ground_truth):

    predicted = order_corners(predicted)
    ground_truth = order_corners(ground_truth)

    intersection, _ = cv2.intersectConvexConvex(
        predicted, ground_truth
    )

    union = (
        cv2.contourArea(predicted)
        + cv2.contourArea(ground_truth)
        - intersection
    )

    if union <= 0:
        return 0.0

    return float(np.clip(intersection / union, 0, 1))


def corner_error(predicted, ground_truth, width, height):

    predicted = order_corners(predicted)
    ground_truth = order_corners(ground_truth)

    # Comparaison indépendante du premier sommet choisi
    error = min(
        np.mean(
            np.linalg.norm(
                np.roll(predicted, shift, axis=0)
                - ground_truth,
                axis=1
            )
        )
        for shift in range(4)
    )

    diagonal = np.hypot(width, height)

    return float(error / diagonal)


def evaluate():

    path = Path("data/smartdoc/prepared/annotations.json")

    dataset = json.loads(path.read_text())

    results = []

    for item in dataset:

        start = time.perf_counter()

        prediction = process_document(item["image"])

        duration = (time.perf_counter() - start) * 1000

        detected = prediction["status"] == "success"

        if detected:

            iou = polygon_iou(
                prediction["corners"],
                item["corners"]
            )

            error = corner_error(
                prediction["corners"],
                item["corners"],
                item["width"],
                item["height"]
            )

        else:
            iou = 0.0
            error = None

        results.append({
            "image": item["image"],
            "video": item["video"],
            "detected": detected,
            "iou": iou,
            "corner_error": error,
            "success": iou >= 0.8,
            "processing_time_ms": duration
        })

        print(f"{item['video']} | IoU = {iou:.3f}")

    return pd.DataFrame(results)


if __name__ == "__main__":

    df = evaluate()

    output = Path("results/evaluation")
    output.mkdir(parents=True, exist_ok=True)

    df.to_csv(output / "metrics.csv", index=False)

    summary = df.groupby("video").agg(
        images=("image", "count"),
        mean_iou=("iou", "mean"),
        detection_rate=("detected", "mean"),
        success_rate=("success", "mean"),
        mean_corner_error=("corner_error", "mean"),
        mean_time_ms=("processing_time_ms", "mean")
    )

    summary.to_csv(output / "summary.csv")

    print("\nRESULTATS GLOBAUX")
    print("-----------------------------")
    print(f"Images : {len(df)}")
    print(f"IoU moyenne : {df['iou'].mean():.4f}")
    print(f"Detection Rate : {df['detected'].mean():.2%}")
    print(f"Success Rate : {df['success'].mean():.2%}")
    print(f"Corner Error : {df['corner_error'].mean():.4%}")
    print(f"Temps moyen : {df['processing_time_ms'].mean():.2f} ms")

    print("\nRESULTATS PAR DOCUMENT")
    print(summary.to_string())

    # Visualisation des performances
    summary["mean_iou"].plot(
        kind="bar",
        color="#2563eb",
        figsize=(8, 5)
    )

    plt.axhline(0.8, color="red", linestyle="--")
    plt.title("IoU moyenne par type de document")
    plt.ylabel("IoU")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output / "iou_comparison.png", dpi=200)
    plt.close()
