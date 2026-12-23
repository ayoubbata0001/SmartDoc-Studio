
import cv2
import numpy as np


def generate_edges(image, method="standard"):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if method == "standard":

        return cv2.Canny(blurred, 50, 150)

    elif method == "sensitive":

        return cv2.Canny(blurred, 25, 75)

    elif method == "clahe":

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)
        enhanced = cv2.GaussianBlur(enhanced, (5, 5), 0)

        return cv2.Canny(enhanced, 50, 150)

    elif method == "lab":

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        combined = np.zeros(gray.shape, dtype=np.uint8)

        for index, channel in enumerate(cv2.split(lab)):

            channel = cv2.GaussianBlur(channel, (5, 5), 0)

            low, high = (30, 90) if index == 0 else (15, 45)

            edges = cv2.Canny(channel, low, high)

            combined = cv2.bitwise_or(combined, edges)

        return combined

    raise ValueError(f"Méthode inconnue : {method}")
