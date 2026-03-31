import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from preprocessing.dataset import CervicalCancerDataset
from model.mask_rcnn import get_model
from config.paths import TRAIN_IMG_DIR, TRAIN_ANN, OUTPUT_DIR


def collate_fn(batch):
    return tuple(zip(*batch))


def train():
    # ================================
    # 🔥 FORCE GPU
    # ================================
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU REQUIRED")

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    print("✅ Using GPU:", torch.cuda.get_device_name(0))

    # ================================
    # Dataset
    # ================================
    dataset = CervicalCancerDataset(
        images_dir=TRAIN_IMG_DIR,
        annotation_path=TRAIN_ANN
    )

    # ⚠️ WINDOWS FIX: num_workers = 0
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,        # 🔴 IMPORTANT
        pin_memory=True
    )

    # ================================
    # Model
    # ================================
    num_classes = 4  # background + mild + moderate + severe
    model = get_model(num_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    # ================================
    # Training Loop
    # ================================
    model.train()
    epochs = 100

    for epoch in range(epochs):
        progress = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        epoch_loss = 0.0

        for images, targets in progress:
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [
                {k: v.to(device, non_blocking=True) for k, v in t.items()}
                for t in targets
            ]

            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            progress.set_postfix(loss=loss.item())

        print(f"Epoch {epoch+1} Avg Loss: {epoch_loss / len(dataloader):.4f}")

    # ================================
    # Save Model
    # ================================
    save_path = f"{OUTPUT_DIR}/mask_rcnn.pth"
    torch.save(model.state_dict(), save_path)
    print("✅ Model saved at:", save_path)
