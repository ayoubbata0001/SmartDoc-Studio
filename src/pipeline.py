
import argparse
import time
from pathlib import Path

import cv2

from .enhancement import generate_edges
from .detection import detect_corners, detect_lines
from .correction import correct_perspective


def process_image(image, rotation=0, method="auto"):

    start = time.perf_counter()

    strategies = (
        ["sensitive", "lab", "standard", "clahe"]
        if method == "auto"
        else [method]
    )

    attempted = []

    for strategy in strategies:

        attempted.append(strategy)

        edges = generate_edges(image, strategy)

        corners = detect_corners(
            edges,
            min_area_ratio=0.07,
            close_kernel=15
        )

        if corners is not None:
            break

    else:

        return {
            "status": "failed",
            "message": "Document non détecté",
            "attempted_methods": attempted
        }

    lines = detect_lines(edges)

    corrected, homography = correct_perspective(
        image, corners
    )

    rotations = {
        90: cv2.ROTATE_90_CLOCKWISE,
        -90: cv2.ROTATE_90_COUNTERCLOCKWISE,
        180: cv2.ROTATE_180
    }

    if rotation in rotations:
        corrected = cv2.rotate(
            corrected, rotations[rotation]
        )

    elapsed = (time.perf_counter() - start) * 1000

    return {
        "status": "success",
        "image": corrected,
        "corners": corners,
        "homography": homography,
        "method": strategy,
        "attempted_methods": attempted,
        "rotation": rotation,
        "lines_count": 0 if lines is None else len(lines),
        "processing_time_ms": round(elapsed, 2)
    }


def process_document(image_path, rotation=0, method="auto"):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Image illisible : {image_path}")

    return process_image(image, rotation, method)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("image")

    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, -90, 180],
        default=0
    )

    parser.add_argument(
        "--method",
        choices=["auto", "standard", "sensitive", "lab", "clahe"],
        default="auto"
    )

    args = parser.parse_args()

    result = process_document(
        args.image, args.rotate, args.method
    )

    if result["status"] == "success":

        output = Path("results/final")
        output.mkdir(parents=True, exist_ok=True)

        name = Path(args.image).stem

        cv2.imwrite(
            str(output / f"{name}_final.png"),
            result["image"]
        )

        print("Document corrigé avec succès")
        print("Méthode :", result["method"])
        print("Méthodes essayées :", result["attempted_methods"])
        print("Temps :", result["processing_time_ms"], "ms")
        print("Lignes détectées :", result["lines_count"])

    else:

        print(result["message"])
        raise SystemExit(1)
