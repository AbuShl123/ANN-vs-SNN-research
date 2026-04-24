import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
from torchmetrics.classification import MulticlassConfusionMatrix
import seaborn as sns
import matplotlib.pyplot as plt

# Hyperparameters
hidden_neurons = 128
batch_size = 128
lr = 1e-3
epochs = 5
data_path = './data'

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

# Energy standard
E_MAC = 3.1 # pJ

# transform
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) # Mean and Std for MNIST-like data
])

# define dataset to use: MNIST, FashionMNIST or EMNIST
dset = 'FashionMNIST'

# this will be set by the script based on dset
num_classes = 0

# ANN class definition
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Block 1: Extracts low-level features (edges)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # Block 2: Extracts mid-level features (curves, junctions)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)

        # After two pools (28 -> 14 -> 7), the feature map is 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, hidden_neurons)
        self.fc2 = nn.Linear(hidden_neurons, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        x = x.view(-1, 64 * 7 * 7)

        x_fc1_relu = F.relu(self.fc1(x))  # This is the layer we track for sparsity
        output = self.fc2(x_fc1_relu)

        return x_fc1_relu, output

def init_data():
    global num_classes
    train_dataset, test_dataset = None, None

    match dset:
        case 'MNIST':
            num_classes = 10
            train_dataset = datasets.MNIST(root=data_path, train=True, download=True, transform=transform)
            test_dataset = datasets.MNIST(root=data_path, train=False, download=True, transform=transform)

        case 'FashionMNIST':
            num_classes = 10
            train_dataset = datasets.FashionMNIST(root=data_path, train=True, download=True, transform=transform)
            test_dataset = datasets.FashionMNIST(root=data_path, train=False, download=True, transform=transform)

        case 'EMNIST':
            num_classes = 62
            train_dataset = datasets.EMNIST(root=data_path, train=True, split='byclass', download=True, transform=transform)
            test_dataset = datasets.EMNIST(root=data_path, train=False, split='byclass', download=True, transform=transform)

        case _:
            raise ValueError('dset must be one of "MNIST", "FashionMNIST" or "EMNIST"')

    # loader arguments based on device type
    loader_kwargs = {'batch_size': batch_size, 'pin_memory': True, 'num_workers': 4, 'persistent_workers': True} if device.type == 'cuda' else {'batch_size': batch_size}
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    return train_dataset, test_dataset, train_loader, test_loader

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def plot_confusion_matrix(conf_matrix):
    plt.figure(figsize=(15, 12))
    # 'annot=False' because 62x62 labels would be too tiny to read
    sns.heatmap(conf_matrix.cpu().numpy(), annot=False, cmap='Blues', fmt='g')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'ANN: {dset} Confusion Matrix')
    plt.show()

def train(model, train_loader):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    if device.type == 'cuda': torch.cuda.synchronize()
    start = time.perf_counter()

    for epoch in range(epochs):
        total_loss = 0
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            # The OptimizedCNN returns only the final logits
            _, output = model(images)
            loss = criterion(output, labels)

            loss.backward()
            optimizer.step()

            _, predicted = torch.max(output.data, 1)
            total_loss += loss.item()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = total_loss / len(train_loader)
        acc = 100 * correct / total
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss:.4f}, Accuracy: {acc:.2f}%")

    if device.type == 'cuda': torch.cuda.synchronize()
    return time.perf_counter() - start

def evaluate(model, test_loader):
    model.eval()
    metric = MulticlassConfusionMatrix(num_classes=num_classes).to(device)

    correct, total = 0, 0
    inference_time = 0
    total_zeros, total_elements, sum_activation = 0.0, 0.0, 0.0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()

            x_relu, output = model(images)

            if device.type == 'cuda': torch.cuda.synchronize()
            inference_time += time.perf_counter() - start

            _, predicted = torch.max(output, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            metric.update(predicted, labels)

            # Sparsity tracked at the bottleneck (FC1 ReLU)
            total_zeros += (x_relu == 0).sum().item()
            total_elements += x_relu.numel()
            sum_activation += x_relu.sum().item()

    # Basic Metrics
    accuracy = correct / total
    inf_time_per_image = inference_time / total

    # Sparsity / Density
    sparsity = total_zeros / total_elements
    activations_per_image = sum_activation / total

    # Conv1: 32 filters * (1*3*3 kernels) * 28*28 outputs
    mac_conv1 = (32 * 1 * 3 * 3) * (28 * 28)
    # Conv2: 64 filters * (32*3*3 kernels) * 14*14 outputs (after first pool)
    mac_conv2 = (64 * 32 * 3 * 3) * (14 * 14)
    # FC layers
    mac_fc1 = model.fc1.in_features * model.fc1.out_features
    mac_fc2 = model.fc2.in_features * model.fc2.out_features

    total_mac_ops = mac_conv1 + mac_conv2 + mac_fc1 + mac_fc2
    energy_per_image = total_mac_ops * E_MAC

    # Printing (truncated for brevity)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Total inference time: {inference_time:.2f}s")
    print(f"Inference time per image: {inf_time_per_image * 1000:.4f}ms")

    print(f"ReLU Sparsity (FC1): {sparsity * 100:.2f}%")
    print(f"Activations per image: {activations_per_image:.2f}")

    print(f"Total MACs per image: {total_mac_ops:,}")
    print(f"Energy per image: {energy_per_image:.2f} pJ")

def main():
    # Setup
    torch.manual_seed(340)
    _, _, train_loader, test_loader = init_data()

    # Initialize model
    print(f"\n--- {dset} CNN model: batch_size={batch_size}, hidden_neurons={hidden_neurons}, num_classes={num_classes}, device={device} ---\n")
    model = SimpleCNN().to(device)

    # Training
    training_time = train(model, train_loader)
    print(f"Training time: {training_time:.2f}s")

    # Evaluation
    print("\n--- Evaluation ---")
    evaluate(model, test_loader)



if __name__ == "__main__":
    main()