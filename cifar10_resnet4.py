import torch
import random
import os
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from torchvision.models.resnet import ResNet, BasicBlock
from torchvision import datasets, transforms


# =========================================================
# 0. Seed
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    if not torch.cuda.is_available():
        print("No GPU available — using CPU.")
        return torch.device("cpu")

    n_gpus = torch.cuda.device_count()
    proc_id = int(os.environ.get("SLURM_PROCID", 0))
    gpu_id = proc_id % n_gpus

    torch.cuda.set_device(gpu_id)
    torch.cuda.set_per_process_memory_fraction(0.1, gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    print(f"[INFO] Process {proc_id} -> GPU {gpu_id} / {n_gpus}")
    return device
    
# =========================================================
# 1. Fonctions utilitaires natives (accuracy)
# =========================================================
class AccuracyMetric:
    def __init__(self):
        self.correct = 0
        self.total = 0

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, outputs, targets):
        preds = outputs.argmax(dim=1)
        self.correct += (preds == targets).sum().item()
        self.total += targets.size(0)

    def compute(self):
        return self.correct / self.total if self.total > 0 else 0.0


# =========================================================
# 2. Training & Validation
# =========================================================
def train_one_epoch(model, loader, optimizer, criterion, device, scaler, scheduler, metric):
    model.train()
    running_loss = 0.0
    metric.reset()

    for inputs, targets in loader:
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Step scheduler **après chaque batch**
        scheduler.step()

        running_loss += loss.item()
        metric.update(outputs, targets)

    epoch_loss = running_loss / len(loader)
    epoch_acc = metric.compute()
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, device, metric):
    model.eval()
    metric.reset()
    for inputs, targets in loader:
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        outputs = model(inputs)
        metric.update(outputs, targets)
    return metric.compute()


# =========================================================
# 3. ResNet18 UltraLight
# =========================================================
class ResNet4(ResNet):
    def __init__(self, num_classes=10):
        super().__init__(block=BasicBlock, layers=[1,1,1,1], num_classes=num_classes)
        self.inplanes = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.maxpool = nn.Identity()
        self.layer1 = self._make_layer(BasicBlock, 16, 1, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 32, 1, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 96, 1, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 96, 1, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(96, num_classes)
        self._replace_relu_by_silu(self)

    def _replace_relu_by_silu(self, module):
        for name, child in module.named_children():
            if isinstance(child, nn.ReLU):
                setattr(module, name, nn.SiLU(inplace=True))
            else:
                self._replace_relu_by_silu(child)


# =========================================================
# 4. Main
# =========================================================
def main(batch_size=256, learning_rate=0.3, momentum=0.9, epochs=4):
    print("starting cifar10 resnet4 training")
    set_seed()

    device = get_device()
    print(f"Using device: {device}")

    # ---------- Data ----------
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])
    data_root = os.environ.get('ALL_CCFRSCRATCH', './data') + '/CIFAR_10'
    train_dataset = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform_test)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=1024, shuffle=False,
                             num_workers=2, pin_memory=True)

    # ---------- Model ----------
    model = ResNet4(num_classes=10).to(device)

    # ---------- Optimizer, Scheduler, AMP ----------
    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    scaler = torch.amp.GradScaler()
    total_steps = epochs * len(train_loader)
    scheduler = OneCycleLR(optimizer, max_lr=learning_rate, total_steps=total_steps,
                           pct_start=0.3, anneal_strategy='cos', final_div_factor=100, div_factor=25)

    # ---------- Metrics natives ----------
    train_metric = AccuracyMetric()
    val_metric = AccuracyMetric()
    
    # ---------- Training loop ----------
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion,
                                                device, scaler, scheduler, train_metric)
        val_acc = validate(model, test_loader, device, val_metric)

        print(f"Epoch {epoch+1}/{epochs} | Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")

    print(f"Final Validation Accuracy: {val_acc:.4f}", flush=True)
    return val_acc


# =========================================================
# Entry point
# =========================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=0.3)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--epochs', type=int, default=4)
    args = parser.parse_args()

    main(batch_size=args.batch_size,
         learning_rate=args.learning_rate,
         momentum=args.momentum,
         epochs=args.epochs)
