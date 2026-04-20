import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# --- 1. PRUNABLE LAYER ---
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # The actual weights of the network
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        
        # Gate scores: Optimizer drives these down to 'prune' connections
        # Starting at 0.0 makes the gate 0.5 (Sigmoid(0))
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x):
        # Sigmoid keeps gates between 0 and 1
        gates = torch.sigmoid(self.gate_scores)
        # Pruning happens here: weight is masked by the gate
        w = self.weight * gates
        return F.linear(x, w, self.bias)

    def get_gates(self):
        return torch.sigmoid(self.gate_scores).detach()

# --- 2. NETWORK ARCHITECTURE ---
class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512, 256)
        self.fc4 = PrunableLinear(256, 10)

        self.bn1 = nn.BatchNorm1d(1024)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))
        return self.fc4(x)

    def get_prunable_layers(self):
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

# --- 3. NORMALIZED SPARSITY LOSS ---
def sparsity_loss(model):
    """Calculates average gate value (L1 penalty)."""
    total_gates = 0
    total_params = 0
    for layer in model.get_prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)
        total_gates += gates.sum()
        total_params += gates.numel()
    # Normalized so Lambda is independent of network size
    return total_gates / total_params

# --- 4. DATA LOADING ---
def get_data(batch_size=256):
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    
    train_data = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)
    test_data = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)
    
    return DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=2), \
           DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=2)

# --- 5. TRAINING & EVALUATION ---
def train(model, loader, optimizer, lam, device):
    model.train()
    correct, total_n = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        
        output = model(imgs)
        # Total Loss = Accuracy + (Heavy Tax * Sparsity)
        loss = F.cross_entropy(output, labels) + (lam * sparsity_loss(model))
        
        loss.backward()
        optimizer.step()
        
        correct += output.argmax(dim=1).eq(labels).sum().item()
        total_n += imgs.size(0)
    return 100.0 * correct / total_n

@torch.no_grad()
def test(model, loader, device):
    model.eval()
    correct, total_n = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        output = model(imgs)
        correct += output.argmax(dim=1).eq(labels).sum().item()
        total_n += imgs.size(0)
    return 100.0 * correct / total_n

@torch.no_grad()
def get_sparsity(model, threshold=0.3):
    """
    Relaxed threshold: a weight is 'pruned' if its gate influence is < 30%.
    This helps visualize progress on complex datasets like CIFAR-10.
    """
    all_gates = np.concatenate([l.get_gates().cpu().numpy().flatten() for l in model.get_prunable_layers()])
    pruned = (all_gates < threshold).sum()
    return 100.0 * pruned / len(all_gates)

# --- 6. EXECUTION LOOP ---
def run(lam, epochs, device):
    print(f"\n>>> TESTING LAMBDA: {lam} <<<")
    train_loader, test_loader = get_data()
    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        train_acc = train(model, train_loader, optimizer, lam, device)
        scheduler.step()
        
        # Monitor all three metrics
        if epoch % 5 == 0 or epoch == 1:
            test_acc = test(model, test_loader, device)
            sparsity = get_sparsity(model)
            print(f"Epoch {epoch:2d} | Train: {train_acc:.1f}% | Test: {test_acc:.1f}% | Sparsity: {sparsity:.1f}%")

    final_acc = test(model, test_loader, device)
    final_sp = get_sparsity(model)
    return model, final_acc, final_sp

def main():
    # CPU is safer for these long runs to avoid GPU sync crashes
    device = torch.device("cpu") 
    print(f"Running on: {device}")

    # Increased Lambdas to prune
    lambdas = [0.05, 0.1, 0.2]
    final_table = {}

    for lam in lambdas:
        model, acc, sp = run(lam, 30, device)
        final_table[lam] = (acc, sp)

    # FINAL REPORT SUMMARY
    print("\n" + "="*45)
    print(f"{'Lambda (Tax)':<12} | {'Test Acc':>10} | {'Sparsity':>10}")
    print("-" * 45)
    for lam, (acc, sp) in final_table.items():
        print(f"{lam:<12} | {acc:>9.2f}% | {sp:>9.2f}%")
    print("="*45)

if __name__ == "__main__":
    main()