import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
from torchmetrics.classification import MulticlassConfusionMatrix
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# Hyperparameters
hidden_config = [128]
batch_size = 128
lr = 1e-3
epochs = 5
data_path = './data'

# model save
save_model = True
ann_model_path = "models/ann_model.pth"

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

# Energy standard
E_MAC = 3.1 # pJ

# transform
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0,), (1,))
])

# define dataset to use: MNIST, FashionMNIST or EMNIST
dset = 'FashionMNIST'

# this will be set by the script based on dset
num_classes = 0

# ANN class definition
class SimpleANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        input_size = 28 * 28

        # Iterate through the hidden layers
        for i in range(len(hidden_config)):
            self.layers.append(nn.Linear(input_size, hidden_config[i]))
            self.layers.append(nn.ReLU())
            input_size = hidden_config[i]

        # final classification layer (no ReLU after this)
        self.layers.append(nn.Linear(input_size, num_classes))

    def forward(self, x):
        x = x.view(-1, 28 * 28)

        for layer in self.layers:
            x = layer(x)

        return x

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

            # forward pass
            output = model(images)
            loss = criterion(output, labels)

            # backward pass
            loss.backward()
            optimizer.step()

            # check accuracy and loss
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

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()

            output = model(images)

            if device.type == 'cuda': torch.cuda.synchronize()
            inference_time += time.perf_counter() - start

            # calculate metrics
            _, predicted = torch.max(output, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            metric.update(predicted, labels)

    # compute basic metrics
    inf_time_per_image = inference_time / total
    accuracy = correct / total
    confusion_matrix = metric.compute()
    per_class_acc = confusion_matrix.diag() / (confusion_matrix.sum(dim=1) + 1e-8)

    # compute theoretical energy
    mac_ops = compute_mac_ops()
    energy_per_image = mac_ops * E_MAC

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Total inference time: {inference_time:.4f}s")
    print(f"Inference time per image: {inf_time_per_image * 1000:.4f} ms")

    print(f"\n--- Energy ---")
    print(f"MAC operations per image: {mac_ops:}")
    print(f"Energy per image: {energy_per_image:.2f} pJ")
    print("Model size (#parameters):", count_params(model))

    print(f"\nPer-class accuracy {per_class_acc}")
    print(f"Confusion matrix: {confusion_matrix}")

def compute_mac_ops():
    mac_ops = 28 * 28 * hidden_config[0]
    for i in range(len(hidden_config) - 1):
        mac_ops += (hidden_config[i] * hidden_config[i + 1])
    mac_ops += num_classes * hidden_config[-1]
    return mac_ops

def main():
    # Setup
    torch.manual_seed(340)
    _, _, train_loader, test_loader = init_data()

    # Initialize model
    print(f"\n--- {dset} ANN model: batch_size={batch_size}, hidden_neurons={hidden_config}, num_classes={num_classes}, device={device} ---\n")
    model = SimpleANN().to(device)

    # Training
    training_time = train(model, train_loader)
    print(f"Training time: {training_time:.2f} s")

    # saving the trained model
    if save_model:
        directory = Path("models")
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ann_model_path)

    # Evaluation
    print("\n--- Evaluation ---")
    evaluate(model, test_loader)



if __name__ == "__main__":
    main()