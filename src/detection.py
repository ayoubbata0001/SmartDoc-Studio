
from pathlib import Path
import json
import cv2
import numpy as np

from .preprocessing import preprocess


def detect_lines(edges):

    min_side = min(edges.shape)

    return cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=int(min_side * 0.15),
        maxLineGap=int(min_side * 0.02)
    )


def detect_corners(edges, min_area_ratio=0.10, close_kernel=5):

    # Fermeture morphologique paramétrable
    kernel = np.ones(
        (close_kernel, close_kernel),
        np.uint8
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    image_area = edges.shape[0] * edges.shape[1]

    for contour in contours[:30]:

        area_ratio = cv2.contourArea(contour) / image_area

        # Seuil de surface paramétrable
        if not min_area_ratio <= area_ratio <= 0.95:
            continue

        perimeter = cv2.arcLength(contour, True)

        for epsilon in (0.015, 0.02, 0.03, 0.04):

            polygon = cv2.approxPolyDP(
                contour,
                epsilon * perimeter,
                True
            )

            if len(polygon) == 4 and cv2.isContourConvex(polygon):
                return polygon.reshape(4, 2)

    return None


if __name__ == "__main__":

    for path in Path("data/raw").glob("*.jpg"):

        image, gray, blurred, edges = preprocess(path)

        output = Path("results/detection") / path.stem
        output.mkdir(parents=True, exist_ok=True)

        # Visualisation des lignes de Hough
        lines = detect_lines(edges)
        hough_image = image.copy()

        if lines is not None:

            for line in lines:

                x1, y1, x2, y2 = line[0]

                cv2.line(
                    hough_image,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    3
                )

        cv2.imwrite(
            str(output / "05_hough.png"),
            hough_image
        )

        # Détection du quadrilatère
        corners = detect_corners(edges)

        result = {
            "status": "not_detected",
            "corners": None
        }

        if corners is not None:

            detected = image.copy()

            cv2.polylines(
                detected,
                [corners],
                True,
                (0, 255, 0),
                5
            )

            for x, y in corners:

                cv2.circle(
                    detected,
                    (int(x), int(y)),
                    12,
                    (0, 0, 255),
                    -1
                )

            cv2.imwrite(
                str(output / "06_corners.png"),
                detected
            )

            result = {
                "status": "detected",
                "corners": corners.tolist()
            }

            print(f"Document détecté : {path.name}")
            print(corners)

        else:

            print(f"Échec de détection : {path.name}")

        (output / "corners.json").write_text(
            json.dumps(result, indent=4)
        )
