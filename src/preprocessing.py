
from pathlib import Path
import cv2


def preprocess(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Image illisible : {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    return image, gray, blurred, edges


if __name__ == "__main__":
    for image_path in Path("data/raw").glob("*.jpg"):
        output = Path("results/preprocessing") / image_path.stem
        output.mkdir(parents=True, exist_ok=True)

        image, gray, blurred, edges = preprocess(image_path)

        cv2.imwrite(str(output / "01_original.png"), image)
        cv2.imwrite(str(output / "02_gray.png"), gray)
        cv2.imwrite(str(output / "03_blurred.png"), blurred)
        cv2.imwrite(str(output / "04_canny.png"), edges)

        print(f"Prétraitement réussi : {image_path.name}")
