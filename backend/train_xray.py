
from pathlib import Path
import json
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    Subset,
    WeightedRandomSampler
)

from torchvision import datasets, transforms, models

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score
)


# --------------------------------------------------
# PROJECT SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "dataset" / "xray"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = 192
BATCH_SIZE = 24
EPOCHS = 5

DEVICE = torch.device("cpu")

torch.set_num_threads(4)

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


print("\nRADIASENSE IMPROVED X-RAY TRAINING", flush=True)
print("Device:", DEVICE, flush=True)


# --------------------------------------------------
# IMAGE TRANSFORMS
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomRotation(degrees=7),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.03, 0.03)
    ),

    transforms.ColorJitter(
        brightness=0.08,
        contrast=0.08
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

validation_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=eval_transform
)

test_dataset = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=eval_transform
)

classes = train_dataset.classes
labels = train_dataset.targets

print("\nClasses:", classes, flush=True)
print("Total training images:", len(train_dataset), flush=True)
print("Test images:", len(test_dataset), flush=True)

print(
    "Class distribution:",
    Counter(labels),
    flush=True
)


# --------------------------------------------------
# STRATIFIED TRAIN / VALIDATION SPLIT
# --------------------------------------------------

indices = list(range(len(labels)))

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.15,
    random_state=SEED,
    stratify=labels
)

train_subset = Subset(
    train_dataset,
    train_indices
)

val_subset = Subset(
    validation_dataset,
    val_indices
)


# --------------------------------------------------
# BALANCED SAMPLING
# --------------------------------------------------

train_counts = Counter(
    labels[index] for index in train_indices
)

sample_weights = [
    1.0 / train_counts[labels[index]]
    for index in train_indices
]

sampler = WeightedRandomSampler(
    weights=torch.DoubleTensor(sample_weights),
    num_samples=len(sample_weights),
    replacement=True
)


train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


print("\nTraining images:", len(train_subset), flush=True)
print("Validation images:", len(val_subset), flush=True)


# --------------------------------------------------
# LOAD PRETRAINED RESNET18
# --------------------------------------------------

print("\nLoading pretrained ResNet18...", flush=True)

weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(weights=weights)

# Freeze all layers initially.
for parameter in model.parameters():
    parameter.requires_grad = False

# Replace the final classification layer.
model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

# Fine-tune the final ResNet block.
for parameter in model.layer4.parameters():
    parameter.requires_grad = True

for parameter in model.fc.parameters():
    parameter.requires_grad = True

model = model.to(DEVICE)


# --------------------------------------------------
# LOSS AND OPTIMIZER
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    [
        {
            "params": model.layer4.parameters(),
            "lr": 0.00001
        },
        {
            "params": model.fc.parameters(),
            "lr": 0.0002
        }
    ],
    weight_decay=0.0001
)


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(loader):

    model.eval()

    actual = []
    predicted = []

    total_loss = 0.0

    with torch.no_grad():

        for images, targets in loader:

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, targets)

            total_loss += (
                loss.item() * images.size(0)
            )

            predicted.extend(
                outputs.argmax(dim=1).cpu().tolist()
            )

            actual.extend(
                targets.cpu().tolist()
            )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        actual,
        predicted
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        actual,
        predicted
    )

    return (
        average_loss,
        accuracy,
        macro_f1,
        balanced_accuracy,
        actual,
        predicted
    )


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

candidate_path = (
    MODEL_DIR / "radiasense_xray_resnet18_improved.pth"
)

best_macro_f1 = -1.0

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    print(
        f"\nStarting Epoch {epoch + 1}/{EPOCHS}",
        flush=True
    )

    for batch_number, (images, targets) in enumerate(
        train_loader
    ):

        images = images.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            targets
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() * images.size(0)
        )

        if (batch_number + 1) % 20 == 0:

            print(
                f"Epoch {epoch + 1}: "
                f"Batch {batch_number + 1}/{len(train_loader)}",
                flush=True
            )

    train_loss = (
        running_loss / len(train_loader.dataset)
    )

    (
        val_loss,
        val_accuracy,
        val_macro_f1,
        val_balanced_accuracy,
        _,
        _
    ) = evaluate(val_loader)

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}\n"
        f"Train Loss: {train_loss:.4f}\n"
        f"Validation Loss: {val_loss:.4f}\n"
        f"Validation Accuracy: {val_accuracy:.4f}\n"
        f"Validation Macro F1: {val_macro_f1:.4f}\n"
        f"Validation Balanced Accuracy: "
        f"{val_balanced_accuracy:.4f}",
        flush=True
    )

    # Select the best model using macro F1.
    if val_macro_f1 > best_macro_f1:

        best_macro_f1 = val_macro_f1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "image_size": IMAGE_SIZE,
                "architecture": "resnet18"
            },
            candidate_path
        )

        print(
            "Improved candidate model saved!",
            flush=True
        )


# --------------------------------------------------
# LOAD BEST CANDIDATE
# --------------------------------------------------

print(
    "\nEvaluating best candidate on test data...",
    flush=True
)

checkpoint = torch.load(
    candidate_path,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)


# --------------------------------------------------
# FINAL TEST EVALUATION
# --------------------------------------------------

(
    test_loss,
    test_accuracy,
    test_macro_f1,
    test_balanced_accuracy,
    y_true,
    y_pred
) = evaluate(test_loader)


report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(classes)))
)


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

results = {
    "model": "ResNet18 Fine-Tuned",
    "classes": classes,
    "image_size": IMAGE_SIZE,
    "epochs": EPOCHS,
    "training_images": len(train_subset),
    "validation_images": len(val_subset),
    "test_images": len(test_dataset),
    "best_validation_macro_f1": best_macro_f1,
    "test_accuracy": test_accuracy,
    "test_macro_f1": test_macro_f1,
    "test_balanced_accuracy": test_balanced_accuracy,
    "test_loss": test_loss,
    "confusion_matrix": matrix.tolist(),
    "classification_report": report,
    "candidate_model": str(candidate_path)
}

report_path = (
    REPORT_DIR / "xray_training_report_improved.json"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )


# --------------------------------------------------
# TRAINING SUMMARY
# --------------------------------------------------

print("\n====================================", flush=True)
print("IMPROVED TRAINING COMPLETED", flush=True)
print("====================================", flush=True)

print(
    "Test Accuracy:",
    round(test_accuracy * 100, 2),
    "%",
    flush=True
)

print(
    "Test Macro F1:",
    round(test_macro_f1, 4),
    flush=True
)

print(
    "Test Balanced Accuracy:",
    round(test_balanced_accuracy * 100, 2),
    "%",
    flush=True
)

print("\nClassification Report:", flush=True)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=classes,
        zero_division=0
    ),
    flush=True
)

print("Confusion Matrix:", flush=True)
print(matrix, flush=True)

print("\nCandidate model:", candidate_path, flush=True)
print("Training report:", report_path, flush=True)
