import cv2
import torch
import numpy as np
from torchvision.transforms import functional as F

from preprocessing.class_mapping import CLASS_ID_TO_NAME, CLASS_ID_TO_COLOR
from model.mask_rcnn import get_model


def predict(image_path, model_path, score_threshold=0.5):
    """
    Runs inference on a single image and returns image
    with ONLY the best (highest confidence) segmentation.
    """

    # -----------------------------
    # Load image
    # -----------------------------
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    output = image.copy()
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    tensor = F.to_tensor(image_rgb).unsqueeze(0)

    # -----------------------------
    # Load model
    # -----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_model(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    tensor = tensor.to(device)

    # -----------------------------
    # Inference
    # -----------------------------
    with torch.no_grad():
        prediction = model(tensor)[0]

    masks = prediction["masks"]
    labels = prediction["labels"]
    scores = prediction["scores"]

    if len(scores) == 0:
        return output

    # -----------------------------
    # Select BEST prediction only
    # -----------------------------
    best_idx = torch.argmax(scores).item()

    if scores[best_idx] < score_threshold:
        return output

    mask = masks[best_idx][0].cpu().numpy() > 0.5
    label = int(labels[best_idx])
    score = scores[best_idx].item()

    class_name = CLASS_ID_TO_NAME[label]
    color = CLASS_ID_TO_COLOR[label]

    # -----------------------------
    # Apply segmentation mask
    # -----------------------------
    colored_mask = np.zeros_like(output)
    colored_mask[mask] = color

    output = cv2.addWeighted(output, 1.0, colored_mask, 0.4, 0)

    # -----------------------------
    # Draw label
    # -----------------------------
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        text = f"{class_name} {int(score * 100)}%"
        cv2.putText(
            output,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    return output
