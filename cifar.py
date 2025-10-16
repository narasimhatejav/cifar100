"""
Simple ResNet50 CIFAR-100 Training Script
All-in-one file for easy training and testing.

Usage:
    Train: python train_simple.py
    Test:  python train_simple.py --test --checkpoint checkpoints/best_model.pth
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
import time
import matplotlib.pyplot as plt
from torch_lr_finder import LRFinder


# ============================================================================
# Configuration
# ============================================================================
class Config:
    # Training
    EPOCHS = 150
    BATCH_SIZE = 128
    LEARNING_RATE = 0.025  # 2.50e-02 - max_lr for OneCycleLR
    WEIGHT_DECAY = 1e-3  # Increased from 5e-4 for better regularization
    MOMENTUM = 0.9

    # Regularization
    LABEL_SMOOTHING = 0.1  # Prevents overconfident predictions
    DROPOUT = 0.2  # Dropout before final FC layer

    # Augmentation
    USE_CUTOUT = True
    CUTOUT_SIZE = 20  # Increased from 16
    USE_AUTOAUGMENT = True  # State-of-the-art augmentation
    USE_COLOR_JITTER = True  # Color variations
    USE_RANDOM_ERASING = True  # Alternative to Cutout

    # Scheduler
    SCHEDULER = 'onecycle'  # Options: 'onecycle', 'cosine', 'hybrid'
    FINAL_DIV_FACTOR = 100  # For OneCycleLR (was 10000 - too aggressive!)
    COSINE_T0 = 20  # For CosineAnnealingWarmRestarts
    COSINE_TMULT = 2  # For CosineAnnealingWarmRestarts

    # Early Stopping
    EARLY_STOP_PATIENCE = 15  # Stop if no improvement for N epochs
    EARLY_STOP_MIN_DELTA = 0.001  # Minimum change to qualify as improvement

    # Paths
    DATA_DIR = './data'
    CHECKPOINT_DIR = './checkpoints'

    # Device
    DEVICE = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    USE_AMP = True if DEVICE == 'cuda' else False  # Mixed precision for CUDA only

    SEED = 42


# ============================================================================
# Data Augmentation
# ============================================================================
class Cutout:
    """Cutout augmentation - randomly masks patches."""
    def __init__(self, size=16):
        self.size = size

    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        mask = np.ones((h, w), np.float32)

        y = np.random.randint(h)
        x = np.random.randint(w)

        y1 = np.clip(y - self.size // 2, 0, h)
        y2 = np.clip(y + self.size // 2, 0, h)
        x1 = np.clip(x - self.size // 2, 0, w)
        x2 = np.clip(x + self.size // 2, 0, w)

        mask[y1:y2, x1:x2] = 0.
        mask = torch.from_numpy(mask).expand_as(img)
        return img * mask


def get_transforms(train=True, config=Config):
    """Get data transforms with enhanced augmentations."""
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)

    if train:
        transform = [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ]

        # Add AutoAugment if enabled (state-of-the-art augmentation)
        if config.USE_AUTOAUGMENT:
            transform.append(transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10))

        # Add ColorJitter if enabled (color variations for robustness)
        if config.USE_COLOR_JITTER:
            transform.append(transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ))

        transform.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

        # Add RandomErasing if enabled (more flexible than Cutout)
        if config.USE_RANDOM_ERASING:
            transform.append(transforms.RandomErasing(
                p=0.5,
                scale=(0.02, 0.33),
                ratio=(0.3, 3.3),
                value='random'
            ))

        # Add Cutout if enabled (alternative to RandomErasing)
        if config.USE_CUTOUT:
            transform.append(Cutout(config.CUTOUT_SIZE))

        return transforms.Compose(transform)
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])


# ============================================================================
# ResNet50 Model
# ============================================================================
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet50(nn.Module):
    def __init__(self, num_classes=100, dropout=0.2):
        super().__init__()
        self.in_channels = 64

        # Initial conv for CIFAR (32x32 images)
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # ResNet layers
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)  # Add dropout for regularization
        self.fc = nn.Linear(512 * 4, num_classes)

        self._init_weights()

    def _make_layer(self, out_channels, blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * 4:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * 4, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels * 4)
            )

        layers = [Bottleneck(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * 4
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)  # Apply dropout before final FC
        return self.fc(x)


# ============================================================================
# Early Stopping
# ============================================================================
class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after given patience."""
    def __init__(self, patience=15, min_delta=0.001, verbose=True):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
            min_delta (float): Minimum change in the monitored quantity to qualify as an improvement.
            verbose (bool): If True, prints a message for each validation loss improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, val_loss, epoch):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_epoch = epoch
            if self.verbose:
                print(f'  EarlyStopping: Initial best loss: {val_loss:.4f}')
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'  EarlyStopping: No improvement for {self.counter}/{self.patience} epochs')
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f'  EarlyStopping: Stopping early! Best was epoch {self.best_epoch} with loss {self.best_loss:.4f}')
        else:
            if self.verbose:
                print(f'  EarlyStopping: Loss improved from {self.best_loss:.4f} to {val_loss:.4f}')
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0

    def reset(self):
        """Reset early stopping state."""
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_epoch = 0


# ============================================================================
# Training & Evaluation
# ============================================================================
def accuracy(output, target, topk=(1, 5)):
    """Calculate top-k accuracy."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


def train_epoch(model, loader, criterion, optimizer, scheduler, device, epoch, use_amp):
    """Train for one epoch."""
    model.train()
    total_loss, correct, total = 0, 0, 0
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    # Get initial learning rate for logging
    initial_lr = optimizer.param_groups[0]['lr']

    pbar = tqdm(loader, desc=f'Epoch {epoch} [Train]')
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)

        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        acc = 100. * correct / total
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix({'loss': f'{total_loss/total:.4f}', 'acc': f'{acc:.2f}%', 'lr': f'{current_lr:.6f}'})

    final_lr = optimizer.param_groups[0]['lr']
    return total_loss / total, 100. * correct / total, final_lr


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss, correct, total = 0, 0, 0

    for inputs, targets in tqdm(loader, desc='Evaluating'):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return total_loss / total, 100. * correct / total


# ============================================================================
# Main Functions
# ============================================================================
def train_model(config=Config):
    """Main training function with all improvements."""
    # Setup
    torch.manual_seed(config.SEED)
    Path(config.CHECKPOINT_DIR).mkdir(exist_ok=True)
    device = torch.device(config.DEVICE)

    print(f"\n{'='*70}")
    print(f"TRAINING CONFIGURATION")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Mixed Precision: {config.USE_AMP}")
    print(f"Epochs: {config.EPOCHS}")
    print(f"Batch Size: {config.BATCH_SIZE}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print(f"Weight Decay: {config.WEIGHT_DECAY}")
    print(f"Dropout: {config.DROPOUT}")
    print(f"Label Smoothing: {config.LABEL_SMOOTHING}")
    print(f"Scheduler: {config.SCHEDULER}")
    print(f"AutoAugment: {config.USE_AUTOAUGMENT}")
    print(f"ColorJitter: {config.USE_COLOR_JITTER}")
    print(f"RandomErasing: {config.USE_RANDOM_ERASING}")
    print(f"Cutout: {config.USE_CUTOUT} (size={config.CUTOUT_SIZE})")
    print(f"{'='*70}\n")

    # Data
    train_dataset = torchvision.datasets.CIFAR100(
        config.DATA_DIR, train=True, download=True,
        transform=get_transforms(train=True, config=config)
    )
    test_dataset = torchvision.datasets.CIFAR100(
        config.DATA_DIR, train=False, download=True,
        transform=get_transforms(train=False, config=config)
    )

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE,
                             shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=4, pin_memory=True)

    # Model with dropout
    model = ResNet50(num_classes=100, dropout=config.DROPOUT).to(device)

    # Loss with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)

    # Optimizer
    optimizer = optim.SGD(model.parameters(), lr=config.LEARNING_RATE,
                         momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY)

    # Scheduler selection
    if config.SCHEDULER == 'onecycle':
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=config.LEARNING_RATE, epochs=config.EPOCHS,
            steps_per_epoch=len(train_loader), pct_start=0.3,
            div_factor=25, final_div_factor=config.FINAL_DIV_FACTOR
        )
        print(f"Using OneCycleLR: max_lr={config.LEARNING_RATE}, final_div_factor={config.FINAL_DIV_FACTOR}")
    elif config.SCHEDULER == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=config.COSINE_T0, T_mult=config.COSINE_TMULT, eta_min=1e-5
        )
        print(f"Using CosineAnnealingWarmRestarts: T_0={config.COSINE_T0}, T_mult={config.COSINE_TMULT}")
    else:
        raise ValueError(f"Unknown scheduler: {config.SCHEDULER}")

    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.EARLY_STOP_PATIENCE,
        min_delta=config.EARLY_STOP_MIN_DELTA,
        verbose=True
    )

    # Training
    best_acc = 0
    best_loss = float('inf')
    print(f"\nStarting training for {config.EPOCHS} epochs...\n")

    for epoch in range(config.EPOCHS):
        start = time.time()
        train_loss, train_acc, final_lr = train_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, epoch, config.USE_AMP
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        elapsed = time.time() - start

        # Calculate train-test gap
        gap = train_acc - test_acc

        print(f"\nEpoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%")
        print(f"           Test Loss={test_loss:.4f}, Test Acc={test_acc:.2f}%, Time={elapsed:.1f}s")
        print(f"           LR={final_lr:.6f}, Gap={gap:.2f}%", end='')

        # Warn if gap is too large
        if gap > 8.0:
            print(f" ⚠️  LARGE GAP!", end='')
        print()

        # Save checkpoint based on test accuracy
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'accuracy': best_acc,
                'test_loss': test_loss
            }, Path(config.CHECKPOINT_DIR) / 'best_model.pth')
            print(f"  ✓ Saved best model (accuracy): {best_acc:.2f}%")

        # Also save based on test loss
        if test_loss < best_loss:
            best_loss = test_loss
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'accuracy': test_acc,
                'test_loss': best_loss
            }, Path(config.CHECKPOINT_DIR) / 'best_loss_model.pth')
            print(f"  ✓ Saved best model (loss): {best_loss:.4f}")

        # Early stopping check
        early_stopping(test_loss, epoch)
        if early_stopping.early_stop:
            print(f"\n{'='*70}")
            print(f"Early stopping triggered at epoch {epoch}")
            print(f"Best test accuracy: {best_acc:.2f}%")
            print(f"Best test loss: {best_loss:.4f}")
            print(f"{'='*70}")
            break

    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"Best test accuracy: {best_acc:.2f}%")
    print(f"Best test loss: {best_loss:.4f}")
    print(f"{'='*70}\n")


def test_model(checkpoint_path, config=Config):
    """Test a trained model."""
    device = torch.device(config.DEVICE)

    # Load data
    test_dataset = torchvision.datasets.CIFAR100(
        config.DATA_DIR, train=False, download=True,
        transform=get_transforms(train=False, config=config)
    )
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=4)

    # Load model
    model = ResNet50(num_classes=100, dropout=config.DROPOUT).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])

    print(f"Testing model from {checkpoint_path}")
    print(f"Checkpoint accuracy: {checkpoint['accuracy']:.2f}%")

    # Evaluate
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.2f}%")


def find_learning_rate(config=Config, start_lr=1e-7, end_lr=10, num_iter=200):
    """Find optimal learning rate using torch-lr-finder package."""
    # Setup
    torch.manual_seed(config.SEED)
    device = torch.device(config.DEVICE)

    print(f"\n{'='*70}")
    print(f"LEARNING RATE FINDER")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Search range: {start_lr:.2e} to {end_lr:.2e}")
    print(f"Number of iterations: {num_iter}")
    print(f"{'='*70}\n")

    # Data - load only training set (no augmentation for LR finder)
    lr_finder_config = Config()
    lr_finder_config.USE_CUTOUT = False
    lr_finder_config.USE_AUTOAUGMENT = False
    lr_finder_config.USE_COLOR_JITTER = False
    lr_finder_config.USE_RANDOM_ERASING = False

    train_dataset = torchvision.datasets.CIFAR100(
        config.DATA_DIR, train=True, download=True,
        transform=get_transforms(train=True, config=lr_finder_config)
    )
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE,
                             shuffle=True, num_workers=4, pin_memory=True)

    # Model
    model = ResNet50(num_classes=100, dropout=0.0).to(device)  # No dropout for LR finder
    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)  # No label smoothing for LR finder
    optimizer = optim.SGD(model.parameters(), lr=start_lr,
                         momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY)

    # Run LR Finder using torch-lr-finder
    lr_finder = LRFinder(model, optimizer, criterion, device=device)
    lr_finder.range_test(train_loader, start_lr=start_lr, end_lr=end_lr,
                         num_iter=num_iter, step_mode='exp')

    # Plot results
    Path('lr_finder_results').mkdir(exist_ok=True)
    save_path = 'lr_finder_results/lr_finder_plot.png'

    # Plot with suggestions
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: LR vs Loss
    lr_finder.plot(ax=ax[0])
    ax[0].set_title('Learning Rate vs Loss')

    # Plot 2: LR vs Loss (log scale)
    lr_finder.plot(ax=ax[1], skip_start=10, skip_end=5)
    ax[1].set_xscale('log')
    ax[1].set_title('Learning Rate vs Loss (Log Scale)')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {save_path}")

    # Get suggested learning rate
    # The steepest gradient method
    suggested_lr, loss = lr_finder.plot(suggest_lr=True, skip_start=10, skip_end=5)
    plt.close()

    # Reset model and optimizer
    lr_finder.reset()

    # Calculate OneCycleLR specific recommendations
    # OneCycleLR uses max_lr as the peak, so we can be more aggressive
    # The steepest descent point is often a good max_lr for OneCycleLR
    conservative_max_lr = suggested_lr / 3  # 1/3 of steepest descent
    recommended_max_lr = suggested_lr / 2   # 1/2 of steepest descent (recommended)
    aggressive_max_lr = suggested_lr        # At steepest descent

    # Calculate what the actual LR range will be during training
    div_factor = 25
    final_div_factor = 10000

    print(f"\n{'='*70}")
    print(f"LR FINDER COMPLETE!")
    print(f"{'='*70}")
    print(f"Search range: {start_lr:.2e} to {end_lr:.2e}")
    print(f"Steepest gradient at: {suggested_lr:.2e}")

    print(f"\n{'='*70}")
    print(f"ONECYCLELR RECOMMENDATIONS (Current scheduler)")
    print(f"{'='*70}")

    print(f"\n1. CONSERVATIVE (Safe, proven convergence)")
    print(f"   max_lr = {conservative_max_lr:.2e}")
    print(f"   → Actual LR range during training:")
    print(f"      Start: {conservative_max_lr/div_factor:.2e} → Peak: {conservative_max_lr:.2e} → End: {conservative_max_lr/final_div_factor:.2e}")
    print(f"   → Command: python train_simple.py --lr {conservative_max_lr:.2e} --epochs 100")

    print(f"\n2. RECOMMENDED (Balanced speed & stability) ⭐")
    print(f"   max_lr = {recommended_max_lr:.2e}")
    print(f"   → Actual LR range during training:")
    print(f"      Start: {recommended_max_lr/div_factor:.2e} → Peak: {recommended_max_lr:.2e} → End: {recommended_max_lr/final_div_factor:.2e}")
    print(f"   → Command: python train_simple.py --lr {recommended_max_lr:.2e} --epochs 100")

    print(f"\n3. AGGRESSIVE (Fast learning, may diverge)")
    print(f"   max_lr = {aggressive_max_lr:.2e}")
    print(f"   → Actual LR range during training:")
    print(f"      Start: {aggressive_max_lr/div_factor:.2e} → Peak: {aggressive_max_lr:.2e} → End: {aggressive_max_lr/final_div_factor:.2e}")
    print(f"   → Command: python train_simple.py --lr {aggressive_max_lr:.2e} --epochs 100")

    print(f"\n{'='*70}")
    print(f"NOTES:")
    print(f"{'='*70}")
    print(f"• OneCycleLR peaks at max_lr around epoch {int(100*0.3)} (30% of training)")
    print(f"• Most training happens at LRs lower than max_lr")
    print(f"• Start with RECOMMENDED, increase if training is stable")
    print(f"• For 200 epochs, use same max_lr (more time at lower LRs)")
    print(f"{'='*70}\n")

    return recommended_max_lr


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ResNet50 CIFAR-100 Training with Advanced Features')
    parser.add_argument('--test', action='store_true', help='Test mode')
    parser.add_argument('--find-lr', action='store_true', help='Run learning rate finder')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                       help='Checkpoint path for testing')

    # Training parameters
    parser.add_argument('--epochs', type=int, default=150, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.025, help='Learning rate (max_lr for schedulers)')
    parser.add_argument('--weight-decay', type=float, default=1e-3, help='Weight decay')

    # Regularization
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate')
    parser.add_argument('--label-smoothing', type=float, default=0.1, help='Label smoothing')

    # Scheduler options
    parser.add_argument('--scheduler', type=str, default='onecycle',
                       choices=['onecycle', 'cosine'],
                       help='LR scheduler: onecycle or cosine')
    parser.add_argument('--final-div-factor', type=int, default=100,
                       help='OneCycleLR final_div_factor (lower=gentler decay)')

    # Augmentation options
    parser.add_argument('--no-autoaugment', action='store_true', help='Disable AutoAugment')
    parser.add_argument('--no-color-jitter', action='store_true', help='Disable ColorJitter')
    parser.add_argument('--no-random-erasing', action='store_true', help='Disable RandomErasing')
    parser.add_argument('--no-cutout', action='store_true', help='Disable Cutout')
    parser.add_argument('--cutout-size', type=int, default=20, help='Cutout patch size')

    # LR Finder parameters
    parser.add_argument('--start-lr', type=float, default=1e-7, help='LR Finder start learning rate')
    parser.add_argument('--end-lr', type=float, default=10, help='LR Finder end learning rate')
    parser.add_argument('--lr-num-iter', type=int, default=200, help='LR Finder number of iterations')

    args = parser.parse_args()

    # Update config with args
    Config.EPOCHS = args.epochs
    Config.BATCH_SIZE = args.batch_size
    Config.LEARNING_RATE = args.lr
    Config.WEIGHT_DECAY = args.weight_decay
    Config.DROPOUT = args.dropout
    Config.LABEL_SMOOTHING = args.label_smoothing
    Config.SCHEDULER = args.scheduler
    Config.FINAL_DIV_FACTOR = args.final_div_factor
    Config.USE_AUTOAUGMENT = not args.no_autoaugment
    Config.USE_COLOR_JITTER = not args.no_color_jitter
    Config.USE_RANDOM_ERASING = not args.no_random_erasing
    Config.USE_CUTOUT = not args.no_cutout
    Config.CUTOUT_SIZE = args.cutout_size

    if args.test:
        test_model(args.checkpoint)
    elif args.find_lr:
        find_learning_rate(Config, start_lr=args.start_lr, end_lr=args.end_lr, num_iter=args.lr_num_iter)
    else:
        train_model(Config)
