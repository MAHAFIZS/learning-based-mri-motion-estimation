from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# -----------------------------
# Synthetic MRI-like data generation
# -----------------------------
def generate_mri_like_frame(
    height: int,
    width: int,
    center_x: float,
    center_y: float,
    radius_x: float,
    radius_y: float,
    noise_std: float = 6.0,
) -> np.ndarray:
    y, x = np.indices((height, width))

    ellipse = (
        ((x - center_x) ** 2) / (radius_x ** 2)
        + ((y - center_y) ** 2) / (radius_y ** 2)
    ) <= 1.0

    frame = np.full((height, width), 35.0, dtype=np.float32)
    frame[ellipse] = 140.0

    inner = (
        ((x - (center_x + 5)) ** 2) / ((radius_x * 0.35) ** 2)
        + ((y - (center_y - 4)) ** 2) / ((radius_y * 0.35) ** 2)
    ) <= 1.0
    frame[inner] = 180.0

    gradient = 12.0 * np.exp(
        -(((x - width / 2) ** 2 + (y - height / 2) ** 2) / (2 * (0.35 * width) ** 2))
    )
    frame += gradient

    noise = np.random.normal(0, noise_std, size=(height, width)).astype(np.float32)
    frame += noise

    frame = np.clip(frame, 0, 255)
    return frame.astype(np.uint8)


def generate_motion_sample(height: int = 96, width: int = 96) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate:
    - frame1
    - frame2
    - ground-truth motion magnitude map
    """
    cx = np.random.uniform(35, 60)
    cy = np.random.uniform(35, 60)
    rx = np.random.uniform(16, 24)
    ry = np.random.uniform(12, 20)

    dx = np.random.uniform(-4, 4)
    dy = np.random.uniform(-4, 4)

    frame1 = generate_mri_like_frame(height, width, cx, cy, rx, ry)
    frame2 = generate_mri_like_frame(height, width, cx + dx, cy + dy, rx, ry)

    # Approximate target using optical-flow magnitude as supervised target
    flow = cv2.calcOpticalFlowFarneback(
        frame1, frame2, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )
    magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).astype(np.float32)

    # Normalize target for stable learning
    if magnitude.max() > 0:
        magnitude = magnitude / magnitude.max()

    return frame1, frame2, magnitude


# -----------------------------
# Dataset
# -----------------------------
class MotionDataset(Dataset):
    def __init__(self, num_samples: int = 1000, height: int = 96, width: int = 96):
        self.samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [
            generate_motion_sample(height, width) for _ in range(num_samples)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        frame1, frame2, target = self.samples[idx]

        x = np.stack([frame1, frame2], axis=0).astype(np.float32) / 255.0
        y = target[None, ...].astype(np.float32)

        return torch.tensor(x), torch.tensor(y)


# -----------------------------
# Model
# -----------------------------
class MotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------
# Training
# -----------------------------
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 8,
) -> Tuple[List[float], List[float]]:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()

        train_loss = running_train_loss / len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                pred = model(x)
                loss = criterion(pred, y)
                running_val_loss += loss.item()

        val_loss = running_val_loss / len(val_loader)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    return train_losses, val_losses


# -----------------------------
# Visualization
# -----------------------------
def save_loss_plot(train_losses: List[float], val_losses: List[float], output_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train loss")
    plt.plot(val_losses, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_curve.png", dpi=220, bbox_inches="tight")
    plt.close()


def save_prediction_examples(
    model: nn.Module,
    dataset: MotionDataset,
    device: torch.device,
    output_dir: Path,
    num_examples: int = 3,
) -> None:
    model.eval()

    plt.figure(figsize=(12, 4 * num_examples))

    with torch.no_grad():
        for i in range(num_examples):
            x, y = dataset[i]
            x_batch = x.unsqueeze(0).to(device)
            pred = model(x_batch).cpu().squeeze().numpy()

            frame1 = x[0].numpy()
            frame2 = x[1].numpy()
            target = y.squeeze().numpy()

            plt.subplot(num_examples, 4, i * 4 + 1)
            plt.imshow(frame1, cmap="gray")
            plt.title("Frame t")
            plt.axis("off")

            plt.subplot(num_examples, 4, i * 4 + 2)
            plt.imshow(frame2, cmap="gray")
            plt.title("Frame t+1")
            plt.axis("off")

            plt.subplot(num_examples, 4, i * 4 + 3)
            plt.imshow(target, cmap="viridis")
            plt.title("Target Motion Map")
            plt.axis("off")

            plt.subplot(num_examples, 4, i * 4 + 4)
            plt.imshow(pred, cmap="viridis")
            plt.title("Predicted Motion Map")
            plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "prediction_examples.png", dpi=220, bbox_inches="tight")
    plt.close()


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    np.random.seed(42)
    torch.manual_seed(42)

    root_dir = Path(__file__).resolve().parent.parent
    output_dir = root_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = MotionDataset(num_samples=800)
    val_dataset = MotionDataset(num_samples=200)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = MotionCNN().to(device)

    train_losses, val_losses = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=8,
    )

    save_loss_plot(train_losses, val_losses, output_dir)
    save_prediction_examples(model, val_dataset, device, output_dir, num_examples=3)

    torch.save(model.state_dict(), output_dir / "motion_cnn.pth")
    print("Saved outputs to output/ directory.")
    print("Saved trained model to output/motion_cnn.pth")


if __name__ == "__main__":
    main()