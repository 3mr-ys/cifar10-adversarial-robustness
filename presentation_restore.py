"""Restore presentation/evaluation state for ML_Project without training.

Place this file in the ML_Project project root (alongside notebooks/, models/, results/).
Run in your notebook: from presentation_restore import *

The definitions below are taken verbatim from 02_cifar10_exploration.ipynb.
Training cells should NOT be rerun during a presentation.
"""

from pathlib import Path
import json
import random
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import resnet18
from torch.utils.data import Dataset, Subset, DataLoader, random_split
from PIL import Image
from tqdm.auto import tqdm
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

_here = Path(__file__).resolve()
PROJECT_ROOT = next((p for p in [_here.parent, *_here.parents] if (p / "notebooks").is_dir() and (p / "models").is_dir()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Move presentation_restore.py into the ML_Project folder")
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = PROJECT_ROOT / "runs"

SPLIT_SEED = 4480
TRAINING_SEED = 606
random.seed(TRAINING_SEED)
np.random.seed(TRAINING_SEED)
torch.manual_seed(TRAINING_SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

EPSILON = 8 / 255
PGD_ALPHA = 2 / 255
PGD_STEPS = 40
PGD_RESTARTS = 3

clean_transform = transforms.ToTensor()
augmentation_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
])

# Original notebook definition: PairedCIFAR10 (cell 14)
class PairedCIFAR10(Dataset):

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # Retrieve the original image index from our training split
        original_idx = int(self.indices[idx])

        # Load the image and corresponding class label
        image = Image.fromarray(self.dataset.data[original_idx])
        label = self.dataset.targets[original_idx]

        # Generate two views of the SAME image
        clean_image = clean_transform(image)
        augmented_image = augmentation_transform(image)

        # Both images retain the same label
        return clean_image, augmented_image, label


# Original notebook definition: SimpleCNN (cell 18)
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Extract spatial features using two convolutional blocks
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)   # 16x16 -> 8x8
        )

        # Convert extracted features into 10 class scores
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# Original notebook definition: ImprovedCNN (cell 27)
class ImprovedCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # ======================================
        # FEATURE EXTRACTION
        # ======================================
        self.features = nn.Sequential(

            # Block 1: 3 -> 32 channels, 32x32 -> 16x16
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2: 32 -> 64 channels, 16x16 -> 8x8
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: 64 -> 128 channels, 8x8 -> 4x4
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # ======================================
        # CLASSIFICATION
        # ======================================
        self.classifier = nn.Sequential(
            nn.Flatten(),                   # 128x4x4 -> 2048 features
            nn.Linear(128 * 4 * 4, 256),    # Learn feature combinations
            nn.ReLU(),
            nn.Dropout(0.5),                # Reduce overfitting during training
            nn.Linear(256, 10)             # Output logits for 10 classes
        )

    # Define how images pass through the network
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Original notebook definition: create_resnet18 (cell 33)
def create_resnet18():

    # Initialize ResNet-18 with randomly initialized weights
    model = resnet18(weights=None)

    # Adapt the first convolution for 32x32 CIFAR-10 images
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )

    # Remove the initial max-pooling to preserve spatial information
    model.maxpool = nn.Identity()

    # Replace the classification layer with 10 output classes
    model.fc = nn.Linear(model.fc.in_features, 10)

    return model


# Original notebook definition: fgsm_attack (cell 42)
def fgsm_attack(model, images, labels, epsilon=EPSILON):

    # Switch to evaluation mode to disable dropout
    # and use fixed BatchNorm statistics
    model.eval()

    # Create a copy of the input images and enable gradients
    # with respect to the pixels, not the model parameters
    x = images.detach().clone().requires_grad_(True)

    # Forward pass: Obtain predictions for the original images
    outputs = model(x)

    # Calculate cross-entropy loss against the true labels
    loss = F.cross_entropy(outputs, labels)

    # Calculate the gradient of loss with respect to input pixels
    gradient = torch.autograd.grad(loss, x)[0]

    # FGSM: Increase loss by perturbing pixels along the gradient sign
    adversarial_images = x.detach() + epsilon * gradient.sign()

    # Ensure pixel values remain within the valid [0, 1] range
    adversarial_images = adversarial_images.clamp(0, 1)

    # Return adversarial images without attached gradients
    return adversarial_images.detach()


# Original notebook definition: pgd_attack (cell 46)
def pgd_attack(model, images, labels, epsilon=EPSILON,
               alpha=PGD_ALPHA, steps=PGD_STEPS):

    # Use evaluation mode to keep BatchNorm and dropout fixed
    model.eval()

    # Preserve the original images
    original = images.detach()

    # Start from a random perturbation within the allowed epsilon range
    adv = original + torch.empty_like(original).uniform_(-epsilon, epsilon)
    adv = adv.clamp(0, 1)

    # Track whether an adversarial candidate causes misclassification
    # at ANY iteration, not only the final iteration
    attack_success = torch.zeros_like(labels, dtype=torch.bool)

    for _ in range(steps):

        # Enable gradients with respect to adversarial image pixels
        adv = adv.detach().requires_grad_(True)

        # Calculate the classification loss and its input gradient
        outputs = model(adv)
        loss = F.cross_entropy(outputs, labels)
        gradient = torch.autograd.grad(loss, adv)[0]

        # Record successful misclassifications at this iteration
        attack_success |= outputs.argmax(dim=1) != labels

        # Move in the direction that increases classification loss
        adv = adv.detach() + alpha * gradient.sign()

        # Project back into the L-infinity epsilon-ball
        adv = torch.max(torch.min(adv, original + epsilon),
                        original - epsilon)

        # Keep pixel values between 0 and 1
        adv = adv.clamp(0, 1)

    # Check the final adversarial images as well
    with torch.no_grad():
        attack_success |= model(adv).argmax(dim=1) != labels

    return adv.detach(), attack_success.detach()


# Original notebook definition: evaluate_robustness (cell 80)
def evaluate_robustness(model, loader, name,
                        epsilon=EPSILON, alpha=PGD_ALPHA,
                        steps=PGD_STEPS, restarts=PGD_RESTARTS,
                        seed=TRAINING_SEED):

    # ======================================
    # EVALUATION SETUP
    # ======================================

    model.eval()
    torch.manual_seed(seed)

    records = []
    start = time.perf_counter()

    for images, labels in tqdm(loader, desc=name):

        images = images.to(device)
        labels = labels.to(device)

        # ======================================
        # CLEAN PREDICTIONS
        # ======================================

        with torch.no_grad():
            clean_pred = model(images).argmax(1)

        clean_correct = clean_pred == labels

        # ======================================
        # FGSM ATTACK
        # ======================================

        fgsm_images = fgsm_attack(model, images, labels, epsilon)

        with torch.no_grad():
            fgsm_pred = model(fgsm_images).argmax(1)

        # Require correctness before AND after the attack
        fgsm_survive = clean_correct & (fgsm_pred == labels)

        # ======================================
        # PGD ATTACK — MULTIPLE RESTARTS
        # ======================================

        pgd_success = torch.zeros_like(labels, dtype=torch.bool)

        for _ in range(restarts):
            _, success = pgd_attack(
                model, images, labels,
                epsilon=epsilon, alpha=alpha, steps=steps
            )

            # Preserve every successful attack across iterations/restarts
            pgd_success |= success

        pgd_survive = clean_correct & ~pgd_success

        # ======================================
        # SAVE PER-IMAGE RESULTS
        # ======================================

        for i in range(labels.size(0)):
            records.append({
                "true_label": labels[i].item(),
                "clean_pred": clean_pred[i].item(),
                "fgsm_pred": fgsm_pred[i].item(),
                "clean_correct": clean_correct[i].item(),
                "fgsm_survive": fgsm_survive[i].item(),
                "pgd_survive": pgd_survive[i].item()
            })

    # ======================================
    # CALCULATE CONSISTENT METRICS
    # ======================================

    details = pd.DataFrame(records)
    total = len(details)
    clean_count = details["clean_correct"].sum()
    fgsm_count = details["fgsm_survive"].sum()
    pgd_count = details["pgd_survive"].sum()

    summary = {
        "Model": name,
        "Samples": total,
        "Clean Accuracy (%)": 100 * clean_count / total,
        "FGSM Robust Accuracy (%)": 100 * fgsm_count / total,
        "PGD Robust Accuracy (%)": 100 * pgd_count / total,
        "FGSM ASR (%)": (
            100 * (clean_count - fgsm_count) / clean_count
            if clean_count > 0 else float("nan")
        ),
        "PGD ASR (%)": (
            100 * (clean_count - pgd_count) / clean_count
            if clean_count > 0 else float("nan")
        ),
        "Runtime (s)": time.perf_counter() - start
    }

    # Robust accuracy cannot exceed clean accuracy
    assert fgsm_count <= clean_count
    assert pgd_count <= clean_count

    return summary, details



# ----------------------- Data and split -----------------------
train_data = datasets.CIFAR10(root=DATA_DIR, train=True, download=False, transform=None)
test_data = datasets.CIFAR10(root=DATA_DIR, train=False, download=False, transform=None)
class_names = train_data.classes
clean_train_data = datasets.CIFAR10(root=DATA_DIR, train=True, download=False, transform=clean_transform)
clean_test_data = datasets.CIFAR10(root=DATA_DIR, train=False, download=False, transform=clean_transform)

split_path = RESULTS_DIR / "cifar10_split_indices.npz"
if split_path.is_file():
    with np.load(split_path) as splits:
        train_indices = splits["train_indices"].copy()
        val_indices = splits["val_indices"].copy()
else:
    _train_split, _val_split = random_split(train_data, [45000, 5000], generator=torch.Generator().manual_seed(SPLIT_SEED))
    train_indices = np.asarray(_train_split.indices)
    val_indices = np.asarray(_val_split.indices)
assert len(train_indices)==45000 and len(val_indices)==5000
assert not np.intersect1d(train_indices,val_indices).size

train_subset = Subset(train_data, train_indices)
val_subset = Subset(train_data, val_indices)
train_pairs = PairedCIFAR10(train_data, train_indices)
train_clean = Subset(clean_train_data, train_indices)
val_clean = Subset(clean_train_data, val_indices)
TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
train_loader = DataLoader(train_clean,batch_size=TRAIN_BATCH_SIZE,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(TRAINING_SEED))
paired_loader = DataLoader(train_pairs,batch_size=TRAIN_BATCH_SIZE,shuffle=True,num_workers=0)
val_loader = DataLoader(val_clean,batch_size=EVAL_BATCH_SIZE,shuffle=False,num_workers=0)
test_loader = DataLoader(clean_test_data,batch_size=EVAL_BATCH_SIZE,shuffle=False,num_workers=0)
augmented_dataset = datasets.CIFAR10(root=DATA_DIR,train=True,download=False,transform=augmentation_transform)
train_subset_v2 = Subset(augmented_dataset,train_indices)
train_loader_v2 = DataLoader(train_subset_v2,batch_size=128,shuffle=True,num_workers=0)

# ----------------------- Saved model weights -----------------------
# Map to exact filenames used by this notebook. Load on CPU first for less GPU-memory pressure.
def _restore(factory, filename):
    path = MODELS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required model checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model_state_dict" not in state:
        raise KeyError(f"Checkpoint {filename} lacks model_state_dict")
    network = factory()
    network.load_state_dict(state["model_state_dict"], strict=True)
    return network.to(device).eval(), state

model, checkpoint_baseline = _restore(SimpleCNN, "baseline_cnn_reproduced_epoch10.pth")
model_v2, checkpoint_v2 = _restore(ImprovedCNN, "improved_cnn_reproduced_best.pth")
model_resnet_clean, checkpoint_resnet = _restore(create_resnet18, "resnet18_clean_matched_best.pth")
model_hybrid, checkpoint_hybrid = _restore(ImprovedCNN, "improved_cnn_hybrid_best.pth")
model_h2, checkpoint_h2 = _restore(ImprovedCNN, "improved_cnn_h2_best.pth")
model_h3, checkpoint_h3 = _restore(ImprovedCNN, "improved_cnn_h3_best.pth")
model_h4, checkpoint_h4 = _restore(ImprovedCNN, "improved_cnn_h4_best.pth")
model_h5, checkpoint_h5 = _restore(ImprovedCNN, "improved_cnn_h5_best.pth")

models = {"Baseline CNN": model, "Improved CNN": model_v2, "ResNet-18": model_resnet_clean}
final_model = model_h5
model_loaded = model_h5

save_path = MODELS_DIR / "baseline_cnn_reproduced_epoch10.pth"
save_path_v2 = MODELS_DIR / "improved_cnn_reproduced_best.pth"
best_path_resnet = MODELS_DIR / "resnet18_clean_matched_best.pth"
hybrid_best_path = MODELS_DIR / "improved_cnn_hybrid_best.pth"
h2_best_path = MODELS_DIR / "improved_cnn_h2_best.pth"
h3_best_path = MODELS_DIR / "improved_cnn_h3_best.pth"
h4_best_path = MODELS_DIR / "improved_cnn_h4_best.pth"
h5_best_path = MODELS_DIR / "improved_cnn_h5_best.pth"
selected_path = h5_best_path

# Histories: baseline and matched ResNet history are stored in checkpoint files.
history = checkpoint_baseline.get("history", [])
history_df = pd.DataFrame(history)
_resnet_last_path = MODELS_DIR / "resnet18_clean_matched_last.pth"
if _resnet_last_path.exists():
    _resnet_last = torch.load(_resnet_last_path,map_location="cpu",weights_only=True)
    history_resnet = _resnet_last.get("history", checkpoint_resnet.get("history", []))
else:
    history_resnet = checkpoint_resnet.get("history", [])
history_df_resnet = pd.DataFrame(history_resnet)
# The improved CNN best checkpoint does not include all training epochs.
history_v2 = checkpoint_v2.get("history", [])
history_df_v2 = pd.DataFrame(history_v2)

def _load_history(key, checkpoint):
    path = RESULTS_DIR / f"{key.lower()}_training_history.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(checkpoint.get("history", []))

history_hybrid = _load_history("h1",checkpoint_hybrid)
history_h2 = _load_history("h2",checkpoint_h2)
history_h3 = _load_history("h3",checkpoint_h3)
history_h4 = _load_history("h4",checkpoint_h4)
history_h5 = _load_history("h5",checkpoint_h5)
history_df_hybrid = pd.DataFrame(history_hybrid)
history_hybrid_df = pd.DataFrame(checkpoint_hybrid.get("history", []))
histories = {"H1":history_hybrid, "H2":history_h2, "H3":history_h3, "H4":history_h4, "H5":history_h5}

# ----------------------- Stored result tables -----------------------
def _csv(filename):
    path = RESULTS_DIR / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

h5_results = _csv("hybrid_h1_h5_comparison.csv")
evaluation_df = _csv("hybrid_unified_validation.csv")
test_results_df = _csv("h5_final_test_metrics.csv")
test_details = _csv("h5_final_test_predictions.csv")
final_comparison_df = _csv("final_model_comparison.csv")
evaluation_details = {}
for key, filename in {
    "H1 — Equal": "h1_validation_predictions.csv",
    "H3 — PGD-focused": "h3_validation_predictions.csv",
    "H5 — Weight decay": "h5_validation_predictions.csv"
}.items():
    path=RESULTS_DIR / filename
    if path.exists():
        evaluation_details[key] = pd.read_csv(path)

selection_path = RESULTS_DIR / "final_model_selection.json"
final_selection = json.loads(selection_path.read_text()) if selection_path.exists() else None
LOSS_WEIGHTS = {"clean":.25,"augmented":.25,"fgsm":.25,"pgd":.25}
H2_WEIGHTS = {"clean":.35,"augmented":.25,"fgsm":.15,"pgd":.25}
H3_WEIGHTS = {"clean":.25,"augmented":.25,"fgsm":.15,"pgd":.35}
H4_WEIGHTS = LOSS_WEIGHTS.copy()
H5_WEIGHTS = LOSS_WEIGHTS.copy()

# Convenient model selector for the presentation demo.
model_registry = {"Baseline CNN":model,"Improved CNN":model_v2,"ResNet-18":model_resnet_clean,
                  "H1":model_hybrid,"H2":model_h2,"H3":model_h3,"H4":model_h4,"H5 — Defended CNN":model_h5}

print(f"RESTORED: {len(model_registry)} models, CIFAR-10 test={len(test_loader.dataset)} images, device={device}")
print("AVAILABLE: model, model_v2, model_resnet_clean, model_hybrid, model_h2..model_h5, final_model,")
print("           models, test_loader, val_loader, fgsm_attack, pgd_attack, evaluation tables")
if len(history_v2)==0:
    print("NOTE: improved CNN epoch-by-epoch training history was not saved inside its best checkpoint;")
    print("      its original plots remain visible in the saved notebook, but history_v2 cannot be reconstructed exactly.")
