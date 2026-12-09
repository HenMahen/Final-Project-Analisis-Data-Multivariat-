import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import NUM_CLASSES, IMG_SIZE, RANDOM_SEED


class ChineseCharDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        img = np.ascontiguousarray(img, dtype=np.uint8)
        tensor = torch.from_numpy(img).float().div_(255.0).unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor, label


class SimpleAugmentation:
    def __init__(self, rotation_deg=10, translate_frac=0.05, noise_std=0.02):
        self.rotation_deg = rotation_deg
        self.translate_frac = translate_frac
        self.noise_std = noise_std

    def __call__(self, img):
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std * 255, size=img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super(BaselineCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ImprovedCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.4):
        super(ImprovedCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.0):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNetCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.3, base_width=32):
        super(ResNetCNN, self).__init__()
        w = base_width

        self.stem = nn.Sequential(
            nn.Conv2d(1, w, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = nn.Sequential(
            BasicBlock(w, w, stride=1, dropout=0.0),
            BasicBlock(w, w, stride=1, dropout=0.0),
        )

        self.layer2 = nn.Sequential(
            BasicBlock(w, w * 2, stride=2, dropout=0.05),
            BasicBlock(w * 2, w * 2, stride=1, dropout=0.05),
        )

        self.layer3 = nn.Sequential(
            BasicBlock(w * 2, w * 4, stride=2, dropout=0.1),
            BasicBlock(w * 4, w * 4, stride=1, dropout=0.1),
        )

        self.layer4 = nn.Sequential(
            BasicBlock(w * 4, w * 8, stride=2, dropout=0.15),
            BasicBlock(w * 8, w * 8, stride=1, dropout=0.15),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(w * 8, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.head(x)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_imgs, batch_labels in dataloader:
        batch_imgs = batch_imgs.to(device)
        batch_labels = batch_labels.to(device)

        optimizer.zero_grad()
        outputs = model(batch_imgs)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_imgs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += batch_labels.size(0)
        correct += (predicted == batch_labels).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_imgs, batch_labels in dataloader:
            batch_imgs = batch_imgs.to(device)
            batch_labels = batch_labels.to(device)

            outputs = model(batch_imgs)
            loss = criterion(outputs, batch_labels)

            running_loss += loss.item() * batch_imgs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    num_epochs=30,
    save_dir=None,
    model_name="model",
    patience=7,
):
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = 0.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    start_time = time.time()

    if save_dir is None:
        save_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
        )
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(num_epochs):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, val_preds, val_labels = evaluate(
            model, val_loader, criterion, device
        )

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        epoch_time = time.time() - epoch_start
        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "train_loss": train_loss,
            }
            save_path = os.path.join(save_dir, f"{model_name}_best.pth")
            torch.save(checkpoint, save_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping pada epoch {epoch+1}.")
                break

    total_time = time.time() - start_time
    history_path = os.path.join(save_dir, f"{model_name}_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return history, best_val_acc


def load_model(model_class, checkpoint_path, device, **model_kwargs):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {checkpoint_path}")

    model = model_class(**model_kwargs)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Model dimuat: {checkpoint_path} (epoch {checkpoint.get('epoch', '?')})")
    return model


def train_model_enhanced(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    num_epochs=30,
    save_dir=None,
    model_name="model",
    patience=7,
    shifted_val_loader=None,
    selection="combo",
):
    history = {
        "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
        "val_acc_shifted": [], "lr": [],
    }
    best_score = -1.0
    best_metrics = {}
    epochs_without_improvement = 0

    if save_dir is None:
        save_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
        )
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        val_acc_shifted = float("nan")
        if shifted_val_loader is not None:
            _, val_acc_shifted, _, _ = evaluate(
                model, shifted_val_loader, criterion, device
            )

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_acc_shifted"].append(val_acc_shifted)
        history["lr"].append(current_lr)

        if selection == "shifted" and shifted_val_loader is not None:
            score = val_acc_shifted
        elif selection == "combo" and shifted_val_loader is not None:
            score = 0.5 * (val_acc + val_acc_shifted)
        else:
            score = val_acc

        if score > best_score:
            best_score = score
            best_metrics = {
                "epoch": epoch + 1,
                "val_acc": val_acc,
                "val_acc_shifted": val_acc_shifted,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "score": score,
            }
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "train_loss": train_loss,
                "val_acc_shifted": val_acc_shifted,
                "selection_score": score,
            }
            save_path = os.path.join(save_dir, f"{model_name}_best.pth")
            torch.save(checkpoint, save_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping pada epoch {epoch+1}.")
                break

    history_path = os.path.join(save_dir, f"{model_name}_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return history, best_score, best_metrics


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Menggunakan GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Menggunakan CPU")
    return device


def set_seed(seed=RANDOM_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict_proba(models, images, device, batch_size=64, tta=None, num_workers=0):
    if not isinstance(models, (list, tuple)):
        models = [models]

    n = len(images)
    total = np.zeros((n, NUM_CLASSES), dtype=np.float64)

    if tta is not None:
        variants = [tta.variants(images[i]) for i in range(n)]
        n_variants = len(variants[0])
    else:
        variants = [None] * n
        n_variants = 1

    for v in range(n_variants):
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = []
            for i in range(start, end):
                arr = images[i] if variants[i] is None else variants[i][v]
                batch.append(np.ascontiguousarray(arr, dtype=np.uint8))
            x = torch.from_numpy(np.stack(batch)).float().div_(255.0).unsqueeze(1)
            x = x.to(device)

            for model in models:
                model.eval()
                probs = torch.softmax(model(x), dim=1).cpu().numpy()
                total[start:end] += probs

    total /= (len(models) * n_variants)
    return total


def domain_shift_images(images, dilate=1, blur_sigma=0.7, seed=42):
    from scipy import ndimage

    out = np.empty_like(images)
    for i, img in enumerate(images):
        a = img
        if dilate > 0:
            mask = a > 100
            if mask.any():
                mask = ndimage.binary_dilation(mask, structure=np.ones((3, 3)),
                                               iterations=dilate)
                b = a.copy()
                b[~mask] = 0
                a = b
        if blur_sigma > 0:
            a = np.clip(ndimage.gaussian_filter(a.astype(np.float32), blur_sigma),
                        0, 255).astype(np.uint8)
        out[i] = a
    return out
