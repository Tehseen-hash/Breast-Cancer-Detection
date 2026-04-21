"""
CNN Training Script - Breast Cancer Detection (PyTorch)
Uses BreaKHis dataset with MobileNetV2 transfer learning via torchvision.

Trains two models:
  1. Binary classifier: Benign vs. Malignant
  2. Stage classifier: Stage I-IV (proxy via malignant sub-types)

Usage:
    python train.py
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# ----------------------------------------------
# Configuration
# ----------------------------------------------
BASE_DIR    = Path(__file__).parent
DATASET_DIR = BASE_DIR / "Dataset"
CSV_PATH    = DATASET_DIR / "Folds.csv"
MODELS_DIR  = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

IMG_SIZE     = 224
BATCH_SIZE   = 32
EPOCHS       = 20
LR           = 1e-4
FOLD         = 1
MAGNIFICATIONS = [40, 100, 200, 400]
PATIENCE      = 5    # Early stopping patience

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True # Optimize for fixed input sizes


# Sub-type to stage index (0-based)
SUBTYPE_STAGE_MAP = {
    'mucinous_carcinoma': 0,   # Stage I
    'papillary_carcinoma': 1,  # Stage II
    'ductal_carcinoma': 2,     # Stage III (Index 2)
    'lobular_carcinoma': 3,    # Stage IV (Index 3)
}
STAGE_NAMES = ['Stage I', 'Stage II', 'Stage III', 'Stage IV']

# ----------------------------------------------
# Data Loading
# ----------------------------------------------
def load_data():
    print('[INFO] Loading Folds.csv ...')
    df = pd.read_csv(CSV_PATH)
    df = df[(df['fold'] == FOLD) & (df['mag'].isin(MAGNIFICATIONS))].copy()
    print(f'[INFO] Rows matched: {len(df)} (Fold={FOLD}, Mags={MAGNIFICATIONS})')

    # CSV paths: BreaKHis_v1/histology_slides/...
    # Actual disk: Dataset/BreaKHis_v1/BreaKHis_v1/histology_slides/...
    # We try the direct path first, then the nested variant
    def resolve_path(fname):
        direct = DATASET_DIR / fname.replace('/', os.sep)
        if direct.exists():
            return str(direct)
        # Try with extra BreaKHis_v1 prefix
        nested = DATASET_DIR / ('BreaKHis_v1' + os.sep + fname.replace('/', os.sep))
        if nested.exists():
            return str(nested)
        return str(direct)  # return original even if missing, drop later

    df['full_path'] = df['filename'].apply(resolve_path)

    def get_label(path):
        p = path.replace('\\', '/')
        if '/benign/' in p: return 0
        return 1

    def get_subtype(path):
        p = path.replace('\\', '/').lower()
        for k in SUBTYPE_STAGE_MAP:
            if k in p: return k
        return None

    df['binary_label'] = df['full_path'].apply(get_label)
    df['subtype']      = df['full_path'].apply(get_subtype)
    df['stage_label']  = df['subtype'].map(SUBTYPE_STAGE_MAP)

    # Drop missing files
    exists = df['full_path'].apply(os.path.exists)
    df = df[exists].reset_index(drop=True)
    print(f'[INFO] Files found: {len(df)}')

    train_df = df[df['grp'] == 'train'].reset_index(drop=True)
    test_df  = df[df['grp'] == 'test'].reset_index(drop=True)

    if len(test_df) == 0:
        train_df, test_df = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df['binary_label'])
        train_df = train_df.reset_index(drop=True)
        test_df  = test_df.reset_index(drop=True)

    print(f'[INFO] Train: {len(train_df)} | Test: {len(test_df)}')
    bc = train_df['binary_label'].value_counts()
    print(f'[INFO] Benign: {bc.get(0,0)} | Malignant: {bc.get(1,0)}')
    return train_df, test_df

# ----------------------------------------------
# Dataset class
# ----------------------------------------------
class HistoDataset(Dataset):
    def __init__(self, df, label_col, transform=None):
        self.paths  = df['full_path'].values
        self.labels = df[label_col].values.astype(np.int64)
        self.transform = transform

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]


TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
TEST_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ----------------------------------------------
# Model Builder
# ----------------------------------------------
def build_model(num_classes: int, dropout: float = 0.5):
    """MobileNetV2 with custom classifier head."""
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    # Freeze feature extractor
    for p in model.features.parameters():
        p.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(dropout * 0.6),
        nn.Linear(256, num_classes)
    )
    return model.to(DEVICE)


# ----------------------------------------------
# Training Loop
# ----------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(imgs)
        preds = outputs.argmax(dim=1) if outputs.shape[1] > 1 else (torch.sigmoid(outputs[:,0]) > 0.5).long()
        correct += (preds == labels).sum().item()
        total += len(imgs)
    return total_loss / total, correct / total


def eval_epoch(model, loader, criterion, num_classes):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * len(imgs)
            preds = outputs.argmax(dim=1) if num_classes > 1 else (torch.sigmoid(outputs[:,0]) > 0.5).long()
            correct += (preds == labels).sum().item()
            total += len(imgs)
    return total_loss / total, correct / total


def train_model(model, train_loader, val_loader, criterion, name, num_classes, epochs=EPOCHS):
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_val_acc = 0.0
    best_state   = None
    hist = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}
    no_improve = 0

    print(f'\n  Training on: {DEVICE}')
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        vl_loss, vl_acc = eval_epoch(model, val_loader, criterion, num_classes)
        scheduler.step(vl_loss)

        hist['train_loss'].append(tr_loss)
        hist['train_acc'].append(tr_acc)
        hist['val_loss'].append(vl_loss)
        hist['val_acc'].append(vl_acc)

        print(f'  Epoch {epoch:2d}/{epochs} | '
              f'Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.1f}% | '
              f'Val Loss: {vl_loss:.4f} Acc: {vl_acc*100:.1f}%')

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve   = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f'  [Early Stop] No improvement for {PATIENCE} epochs.')
                break

    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)

    return model, hist


# ----------------------------------------------
# Evaluation & Plots
# ----------------------------------------------
def get_predictions(model, loader, num_classes):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            out  = model(imgs)
            if num_classes == 1:
                probs = torch.sigmoid(out[:,0]).cpu().numpy()
                preds = (probs > 0.5).astype(int)
                all_probs.extend(probs)
            else:
                probs = torch.softmax(out, dim=1).cpu().numpy()
                preds = probs.argmax(axis=1)
                all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_history(hist, name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0e0e1f')
    for ax in axes: ax.set_facecolor('#12122a')

    axes[0].plot(hist['train_acc'], label='Train Acc',  color='#818cf8', linewidth=2)
    axes[0].plot(hist['val_acc'],   label='Val Acc',    color='#f472b6', linewidth=2)
    axes[0].set_title(f'{name} - Accuracy', color='white'); axes[0].legend()
    axes[0].tick_params(colors='#94a3b8'); axes[0].grid(True, alpha=0.2)

    axes[1].plot(hist['train_loss'], label='Train Loss', color='#818cf8', linewidth=2)
    axes[1].plot(hist['val_loss'],   label='Val Loss',   color='#f472b6', linewidth=2)
    axes[1].set_title(f'{name} - Loss', color='white'); axes[1].legend()
    axes[1].tick_params(colors='#94a3b8'); axes[1].grid(True, alpha=0.2)

    plt.tight_layout()
    path = MODELS_DIR / f'{name}_history.png'
    plt.savefig(path, dpi=100, bbox_inches='tight', facecolor='#0e0e1f')
    plt.close()
    print(f'[INFO] Saved plot - {path}')


def plot_confusion(y_true, y_pred, labels, name, cmap='Purples'):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(max(5, len(labels)+2), max(4, len(labels)+1)))
    plt.gcf().patch.set_facecolor('#0e0e1f')
    ax = plt.gca(); ax.set_facecolor('#12122a')
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, linecolor='#1e1e3a')
    plt.title(f'{name} - Confusion Matrix', color='white', pad=14)
    plt.xticks(color='#94a3b8'); plt.yticks(color='#94a3b8')
    path = MODELS_DIR / f'{name}_cm.png'
    plt.tight_layout()
    plt.savefig(path, dpi=100, bbox_inches='tight', facecolor='#0e0e1f')
    plt.close()
    print(f'[INFO] Saved confusion matrix - {path}')


# ----------------------------------------------
# Checkpoint helpers
# ----------------------------------------------
def save_model(model, num_classes, path):
    torch.save({'num_classes': num_classes, 'state_dict': model.state_dict()}, path)
    print(f'[INFO] Model saved - {path}')


# ----------------------------------------------
# Main
# ----------------------------------------------
def main():
    print(f'\n{"="*60}')
    print('  Breast Cancer CNN Training - BreaKHis (PyTorch)')
    print(f'{"="*60}')
    print(f'[INFO] PyTorch {torch.__version__} | Device: {DEVICE}')
    if torch.cuda.is_available():
        print(f'[INFO] GPU: {torch.cuda.get_device_name(0)}')
    else:
        print('[INFO] GPU not found, training on CPU.')
    
    print(f'[INFO] Magnifications: {MAGNIFICATIONS} | Epochs: {EPOCHS}\n')

    train_df, test_df = load_data()

    # -- Split train - train + val
    val_size = max(1, int(0.15 * len(train_df)))
    val_df   = train_df.sample(val_size, random_state=42)
    tr_df    = train_df.drop(val_df.index).reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)

    # --------------------------------------------
    # PHASE 1: BINARY CLASSIFIER
    # --------------------------------------------
    print('\n' + '-'*60)
    print('  [PHASE 1] Binary Classifier -- Benign vs. Malignant')
    print('-'*60)

    tr_bin_ds  = HistoDataset(tr_df,   'binary_label', TRAIN_TRANSFORMS)
    val_bin_ds = HistoDataset(val_df,  'binary_label', TEST_TRANSFORMS)
    test_bin_ds= HistoDataset(test_df, 'binary_label', TEST_TRANSFORMS)

    # Compute class weights for imbalance
    counts = tr_df['binary_label'].value_counts().sort_index()
    weights = torch.FloatTensor([1.0/counts.get(0,1), 1.0/counts.get(1,1)]).to(DEVICE)
    weights = weights / weights.sum()

    tr_bin_loader  = DataLoader(tr_bin_ds,   batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=torch.cuda.is_available())
    val_bin_loader = DataLoader(val_bin_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())
    test_bin_loader= DataLoader(test_bin_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())

    binary_model = build_model(num_classes=2)
    criterion    = nn.CrossEntropyLoss(weight=weights)

    binary_model, hist_bin = train_model(
        binary_model, tr_bin_loader, val_bin_loader,
        criterion, 'BinaryClassifier', num_classes=2, epochs=EPOCHS
    )
    plot_history(hist_bin, 'binary_model')

    # Save model
    binary_path = MODELS_DIR / 'binary_model.pt'
    save_model(binary_model, 2, binary_path)

    # Evaluate
    print('\n[EVAL] Binary Model ...')
    y_true, y_pred, _ = get_predictions(binary_model, test_bin_loader, 2)
    print(classification_report(y_true, y_pred, target_names=['Benign','Malignant'], zero_division=0))
    plot_confusion(y_true, y_pred, ['Benign','Malignant'], 'binary_model', 'Purples')

    # --------------------------------------------
    # PHASE 2: STAGE CLASSIFIER
    # --------------------------------------------
    print('\n' + '-'*60)
    print('  [PHASE 2] Stage Classifier -- Stage I-IV (malignant only)')
    print('-'*60)

    mal_train = tr_df[(tr_df['binary_label']==1) & (tr_df['stage_label'].notna())].copy()
    mal_val   = val_df[(val_df['binary_label']==1) & (val_df['stage_label'].notna())].copy()
    mal_test  = test_df[(test_df['binary_label']==1) & (test_df['stage_label'].notna())].copy()

    print(f'[INFO] Malignant samples - Train: {len(mal_train)} | Val: {len(mal_val)} | Test: {len(mal_test)}')

    if len(mal_train) < 10:
        print('[WARN] Not enough malignant samples for stage training. Skipping.')
    else:
        available_stages = sorted(mal_train['stage_label'].dropna().astype(int).unique())
        num_stages = max(available_stages) + 1
        print(f'[INFO] Stage classes: {available_stages} (num_classes={num_stages})')

        tr_stage_ds  = HistoDataset(mal_train, 'stage_label', TRAIN_TRANSFORMS)
        val_stage_ds = HistoDataset(mal_val,   'stage_label', TEST_TRANSFORMS)
        test_stage_ds= HistoDataset(mal_test,  'stage_label', TEST_TRANSFORMS)

        tr_stage_loader  = DataLoader(tr_stage_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=torch.cuda.is_available())
        val_stage_loader = DataLoader(val_stage_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())
        test_stage_loader= DataLoader(test_stage_ds,batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())

        stage_model  = build_model(num_classes=num_stages)
        stage_crit   = nn.CrossEntropyLoss()

        stage_model, hist_st = train_model(
            stage_model, tr_stage_loader, val_stage_loader,
            stage_crit, 'StageClassifier', num_classes=num_stages, epochs=EPOCHS
        )
        plot_history(hist_st, 'stage_model')

        stage_path = MODELS_DIR / 'stage_model.pt'
        save_model(stage_model, num_stages, stage_path)

        if len(mal_test) >= 5:
            print('\n[EVAL] Stage Model ...')
            y_true_s, y_pred_s, _ = get_predictions(stage_model, test_stage_loader, num_stages)
            labels_s = [STAGE_NAMES[i] for i in sorted(set(y_true_s))]
            print(classification_report(y_true_s, y_pred_s,
                                         target_names=labels_s, zero_division=0))
            plot_confusion(y_true_s, y_pred_s, labels_s, 'stage_model', 'Oranges')

    print(f'\n' + '='*60)
    print('  TRAINING COMPLETE!')
    print(f'  Binary model : {MODELS_DIR / "binary_model.pt"}')
    print(f'  Stage  model : {MODELS_DIR / "stage_model.pt"}')
    print('='*60 + '\n')


if __name__ == '__main__':
    main()
