import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from preprocessing.coco_parser import load_coco_annotations

class CervicalCancerDataset(Dataset):
    def __init__(self, images_dir, annotation_path):
        self.images_dir = images_dir
        self.images, self.annotations = load_coco_annotations(annotation_path)
        self.image_ids = list(self.images.keys())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]
        img_path = os.path.join(self.images_dir, img_info["file_name"])

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        anns = self.annotations.get(img_id, [])

        boxes, masks, labels = [], [], []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                continue

            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

            mask = np.zeros((img_info["height"], img_info["width"]), dtype=np.uint8)
            for seg in ann["segmentation"]:
                pts = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [pts], 1)
            masks.append(mask)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "masks": torch.tensor(np.array(masks), dtype=torch.uint8),
            "image_id": torch.tensor([img_id])
        }

        return image, target
