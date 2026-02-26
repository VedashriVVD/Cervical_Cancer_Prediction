import numpy as np
import cv2


def polygon_to_mask(segmentation, height, width):
    mask = np.zeros((height, width), dtype=np.uint8)

    for poly in segmentation:
        pts = np.array(poly).reshape(-1, 2).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)

    return mask
