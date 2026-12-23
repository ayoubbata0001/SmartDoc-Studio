
from pathlib import Path
import xml.etree.ElementTree as ET
import json

import cv2
import numpy as np


ROOT = Path("data/smartdoc/raw/sampleDataset")
OUTPUT = Path("data/smartdoc/prepared")
STEP = 10


def read_annotations(xml_path):

    root = ET.parse(xml_path).getroot()
    frames = root.findall(".//frame")

    if not frames:
        raise ValueError(f"Aucune annotation : {xml_path}")

    indices = []
    annotations = {}

    for frame in frames:

        index = int(frame.attrib["index"])
        indices.append(index)

        if frame.attrib.get("rejected") == "true":
            continue

        points = {}

        for point in frame.findall("point"):

            points[point.attrib["name"]] = [
                float(point.attrib["x"]),
                float(point.attrib["y"])
            ]

        if all(k in points for k in ["tl", "tr", "br", "bl"]):

            annotations[index] = [
                points["tl"],
                points["tr"],
                points["br"],
                points["bl"]
            ]

    start = min(indices)

    if start not in (0, 1):
        raise ValueError("Index initial inattendu")

    if sorted(indices) != list(range(start, start + len(indices))):
        raise ValueError("Indices XML non consécutifs")

    return annotations, start, len(indices)


def extract_video(video_path, xml_path):

    annotations, start, total = read_annotations(xml_path)

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError(f"Vidéo illisible : {video_path}")

    images_dir = OUTPUT / "images" / video_path.stem
    images_dir.mkdir(parents=True, exist_ok=True)

    records = []
    frame_number = 0

    try:

        while True:

            success, image = capture.read()

            if not success:
                break

            xml_index = frame_number + start

            if frame_number % STEP == 0 and xml_index in annotations:

                filename = f"frame_{xml_index:05d}.png"
                image_path = images_dir / filename

                if not cv2.imwrite(str(image_path), image):
                    raise OSError(f"Écriture impossible : {image_path}")

                corners = annotations[xml_index]

                records.append({
                    "image": str(image_path),
                    "video": video_path.stem,
                    "frame_index": xml_index,
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "corners": corners
                })

                # Aperçu visuel de la première annotation
                if len(records) == 1:

                    preview = image.copy()
                    points = np.rint(corners).astype(np.int32)

                    cv2.polylines(
                        preview, [points], True, (0, 255, 0), 4
                    )

                    preview_dir = OUTPUT / "previews"
                    preview_dir.mkdir(parents=True, exist_ok=True)

                    cv2.imwrite(
                        str(preview_dir / f"{video_path.stem}.png"),
                        preview
                    )

            frame_number += 1

    finally:
        capture.release()

    if frame_number != total:
        raise ValueError(
            f"Désalignement : {frame_number} images, "
            f"{total} annotations XML"
        )

    return records


if __name__ == "__main__":

    dataset = []

    videos = sorted(
        (ROOT / "input_sample").rglob("*.avi")
    )

    for video in videos:

        xml = (
            ROOT
            / "input_sample_groundtruth"
            / f"{video.parent.name}_gt"
            / f"{video.stem}.gt.xml"
        )

        records = extract_video(video, xml)
        dataset.extend(records)

        print(f"{video.name} : {len(records)} images extraites")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    (OUTPUT / "annotations.json").write_text(
        json.dumps(dataset, indent=4)
    )

    print(f"\nTOTAL : {len(dataset)} images annotées")
