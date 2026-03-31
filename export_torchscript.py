import torch
from model.mask_rcnn import get_model

def export_torchscript():
    device = torch.device("cpu")
    print("⚠️ Exporting TorchScript on CPU (required for Mask R-CNN)")

    # Load model
    model = get_model(num_classes=4)
    model.load_state_dict(
        torch.load("outputs/mask_rcnn.pth", map_location=device)
    )
    model.to(device)
    model.eval()

    # IMPORTANT: list of 3D tensors [C, H, W]
    dummy_image = torch.rand(3, 512, 512, device=device)
    dummy_input = [dummy_image]

    print("Tracing model...")

    traced_model = torch.jit.trace(
        model,
        example_inputs=(dummy_input,),
        strict=False
    )

    torchscript_path = "outputs/mask_rcnn.torchscript.pt"
    traced_model.save(torchscript_path)

    print(f"✅ TorchScript model saved at: {torchscript_path}")

if __name__ == "__main__":
    export_torchscript()
