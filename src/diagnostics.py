
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


annotations = json.loads(
    Path("data/smartdoc/prepared/annotations.json").read_text()
)

metrics = pd.read_csv(
    "results/evaluation_baseline/metrics.csv"
)

areas = []

for item in annotations:

    corners = np.array(
        item["corners"], dtype=np.float32
    )

    document_area = cv2.contourArea(corners)

    image_area = item["width"] * item["height"]

    areas.append({
        "image": item["image"],
        "area_ratio": document_area / image_area
    })

df = metrics.merge(
    pd.DataFrame(areas),
    on="image",
    validate="one_to_one"
)

missed = df[df["detected"] == False]

small_documents = missed[missed["area_ratio"] < 0.10]

print("ANALYSE DES ECHECS")
print("-------------------")

print("Documents non détectés :", len(missed))

print(
    "Documents non détectés occupant moins de 10% :",
    len(small_documents)
)

print(missed[["image", "area_ratio"]].to_string(index=False))

df.to_csv(
    "results/evaluation_baseline/diagnostics.csv",
    index=False
)

plt.hist(
    df[df["detected"] == True]["area_ratio"],
    bins=np.linspace(0, 1, 21),
    alpha=0.7,
    label="Détectés",
    color="green"
)

plt.hist(
    missed["area_ratio"],
    bins=np.linspace(0, 1, 21),
    alpha=0.7,
    label="Non détectés",
    color="red"
)

plt.axvline(0.10, color="black", linestyle="--", label="Seuil 10%")

plt.xlabel("Surface du document / surface de l'image")
plt.ylabel("Nombre d'images")
plt.title("Analyse des échecs selon la taille du document")
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/evaluation_baseline/failure_analysis.png",
    dpi=200
)

plt.close()
