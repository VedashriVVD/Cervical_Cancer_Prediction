import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_IMG_DIR = os.path.join(DATASET_DIR, "train")
TRAIN_ANN = os.path.join(DATASET_DIR, "train", "_annotations.coco.json")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
