
from pathlib import Path
import json
import cv2
import numpy as np


def order_corners(points):
    points = np.array(points, dtype=np.float32)

    # Centre du quadrilatère
    center = points.mean(axis=0)

    # Classement des coins dans l'ordre cyclique
    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0]
    )

    points = points[np.argsort(angles)]

    # Commencer par le coin supérieur gauche
    start = np.argmin(points.sum(axis=1))

    return np.roll(points, -start, axis=0)


def correct_perspective(image, corners):

    source = order_corners(corners)

    tl, tr, br, bl = source

    # Estimation de la largeur
    width = int(max(
        np.linalg.norm(br - bl),
        np.linalg.norm(tr - tl)
    ))

    # Estimation de la hauteur
    height = int(max(
        np.linalg.norm(tr - br),
        np.linalg.norm(tl - bl)
    ))

    destination = np.float32([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ])

    # Calcul de la matrice d'homographie
    H = cv2.getPerspectiveTransform(
        source, destination
    )

    # Application de la transformation perspective
    corrected = cv2.warpPerspective(
        image, H, (width, height)
    )

    return corrected, H


if __name__ == "__main__":

    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)

    for path in Path("data/raw").glob("*.jpg"):

        json_path = (
            Path("results/detection")
            / path.stem
            / "corners.json"
        )

        if not json_path.exists():
            print(f"Détection manquante : {path.name}")
            continue

        data = json.loads(json_path.read_text())

        if data["corners"] is None:
            print(f"Correction impossible : {path.name}")
            continue

        image = cv2.imread(str(path))

        corrected, H = correct_perspective(
            image, data["corners"]
        )

        cv2.imwrite(
            str(output / f"{path.stem}_corrected.png"),
            corrected
        )

        print(f"\nDocument corrigé : {path.name}")
        print("Matrice d'homographie :")
        print(H)
