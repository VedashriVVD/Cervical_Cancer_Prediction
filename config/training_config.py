import torch

# ---- Training hyperparameters ----
BATCH_SIZE = 2
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4

# ---- Device configuration ----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
