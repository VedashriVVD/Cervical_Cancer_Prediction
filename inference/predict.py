import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import cv2
import numpy as np
import torchvision.transforms as T

from model.mask_rcnn import get_model


def predict(image_path, model_path="outputs/mask_rcnn.pth"):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_model(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found")

    original = image.copy()
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    transform = T.Compose([T.ToTensor()])
    image_tensor = transform(rgb).to(device)

    with torch.no_grad():
        outputs = model([image_tensor])

    output = outputs[0]

    scores = output["scores"].cpu().numpy()
    masks = output["masks"].cpu().numpy()
    labels = output["labels"].cpu().numpy()

    if len(scores) == 0:
        return original

    best_idx = np.argmax(scores)

    mask = masks[best_idx][0]
    score = scores[best_idx]
    label = labels[best_idx]

    # Initial mask
    binary_mask = mask > 0.5
    binary_mask = binary_mask.astype("uint8")

    # 🔥 Convert to HSV for lesion detection
    hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)

    # Lesion color range (yellow/brown)
    lower = np.array([5, 50, 50])
    upper = np.array([35, 255, 255])

    color_mask = cv2.inRange(hsv, lower, upper)
    color_mask = color_mask // 255

    # Combine with model mask
    refined_mask = binary_mask * color_mask

    # Smooth
    kernel = np.ones((7,7), np.uint8)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel)

    # Keep largest lesion
    contours, _ = cv2.findContours(
        refined_mask.astype("uint8"),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    clean_mask = np.zeros_like(refined_mask)

    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(clean_mask, [largest], -1, 1, -1)

    refined_mask = clean_mask

    # Overlay
    result = original.copy()

    overlay = original.copy()
    overlay[refined_mask == 1] = (0, 0, 255)

    result = cv2.addWeighted(overlay, 0.4, result, 0.6, 0)

    # Border
    contours, _ = cv2.findContours(
        refined_mask.astype("uint8"),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(result, contours, -1, (0,0,255), 1)

    # Label
    class_names = {
        1: "LOW",
        2: "MODERATE",
        3: "SEVERE"
    }

    class_name = class_names.get(int(label), "CANCER")
    confidence = round(score*100,2)

    text = f"{class_name} {confidence}%"

    cv2.putText(
        result,
        text,
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        2
    )

    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite("outputs/result.jpg", result)

    return result


if __name__ == "__main__":

    image_path = "dataset/cancer.jpg"

    result = predict(image_path)

    cv2.imshow("Prediction", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
