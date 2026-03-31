# train_detectron.py

import os
import torch
from tqdm import tqdm

from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.solver import build_optimizer, build_lr_scheduler
from detectron2.data import build_detection_train_loader

from preprocessing.dataset import CervicalCancerDataset
from config.paths import TRAIN_IMG_DIR, TRAIN_ANN, OUTPUT_DIR


def train():

    # ================================
    # Mac Device (MPS or CPU)
    # ================================
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ Using Apple MPS GPU")
    else:
        device = torch.device("cpu")
        print("⚠️ Using CPU")

    # ================================
    # Dataset
    # ================================
    dataset = CervicalCancerDataset(
        images_dir=TRAIN_IMG_DIR,
        annotation_path=TRAIN_ANN
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=2,
        collate_fn=lambda x: tuple(zip(*x))
    )

    # ================================
    # Detectron Config
    # ================================
    cfg = get_cfg()
    cfg.merge_from_file(
        "detectron2/model_zoo/configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )

    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3
    cfg.SOLVER.BASE_LR = 1e-4
    cfg.SOLVER.MAX_ITER = 1000
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.OUTPUT_DIR = OUTPUT_DIR

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    # ================================
    # Model
    # ================================
    model = build_model(cfg)
    model.to(device)

    DetectionCheckpointer(model).load(
        "detectron2://COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl"
    )

    optimizer = build_optimizer(cfg, model)
    scheduler = build_lr_scheduler(cfg, optimizer)

    # ================================
    # Training Loop
    # ================================
    model.train()
    epochs = 100

    for epoch in range(epochs):
        progress = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        epoch_loss = 0.0

        for images, targets in progress:

            images = [img.to(device) for img in images]
            targets = [
                {k: v.to(device) for k, v in t.items()}
                for t in targets
            ]

            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            progress.set_postfix(loss=loss.item())

        scheduler.step()

        print(
            f"Epoch {epoch+1} Avg Loss: {epoch_loss / len(dataloader):.4f}"
        )

    # ================================
    # Save Model
    # ================================
    save_path = f"{OUTPUT_DIR}/detectron_mask_rcnn.pth"
    torch.save(model.state_dict(), save_path)

    print("✅ Model saved at:", save_path)


if __name__ == "__main__":
    train()
