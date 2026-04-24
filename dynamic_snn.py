import time

import torch
import torch.nn as nn
import torch.optim as optim
from torchmetrics.classification import MulticlassConfusionMatrix
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import snntorch as snn
from snntorch import surrogate, spikegen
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
snn_model_path = "models/snn_model.pth"

# SNN-related parameters
num_steps = 25  # time steps
beta = 0.95     # decay

# spike encoding: 'rate' or 'latency'
spike_strategy = 'rate'

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

# energy model
E_AC = 0.9      # accumulate ~ 1 unit
E_spike = 0.1   # spike cost

# transform
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0,), (1,))
])

# define dataset to use: MNIST, FashionMNIST or EMNIST
dset = 'FashionMNIST'

# this will be set by the script based on dset
num_classes = 0


# SNN Model definition
class SimpleSNN(nn.Module):
    def __init__(self, hidden_sizes):
        super().__init__()
        self.fc_layers = nn.ModuleList()
        self.lif_layers = nn.ModuleList()
        input_size = 28 * 28

        for size in hidden_sizes:
            self.fc_layers.append(nn.Linear(input_size, size))
            self.lif_layers.append(snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid()))
            input_size = size

    def forward(self, x):
        x = x.view(num_steps, x.size(1), -1)

        # Initialize membrane potentials
        mems = [lif.init_leaky() for lif in self.lif_layers]

        # for recording spikes
        spk_recs = [[] for _ in range(len(self.lif_layers))]

        for step in range(num_steps):
            current_spikes = x[step]

            for i, (fc, lif) in enumerate(zip(self.fc_layers, self.lif_layers)):
                cur = fc(current_spikes)
                spk, mems[i] = lif(cur, mems[i])
                spk_recs[i].append(spk)
                current_spikes = spk

        # returning spikes accumulated over all time steps
        return [torch.stack(rec) for rec in spk_recs]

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

def get_spikes(data):
    if spike_strategy == 'rate':
        return spikegen.rate(data, num_steps=num_steps, gain=0.25)
    elif spike_strategy == 'latency':
        return spikegen.latency(data, num_steps, tau=5, threshold=0.01, clip=True, normalize=True, linear=True)
    else:
        raise ValueError('spike_strategy must be one of "rate" or "latency"')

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
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    start = time.perf_counter()

    for epoch in range(epochs):
        total_loss, correct, total = 0, 0, 0

        for data, targets in train_loader:
            data, targets = data.to(device), targets.to(device)

            optimizer.zero_grad()

            # forward pass
            spike_data = get_spikes(data)
            spikes  = model(spike_data)

            # Sum spikes over the time window for the final layer
            spk_sum = spikes[-1].sum(dim=0)
            loss = loss_fn(spk_sum, targets)

            # backward pass
            loss.backward()
            optimizer.step()

            # check accuracy and loss
            total_loss += loss.item()
            _, predicted = torch.max(spk_sum.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

        epoch_loss = total_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")

    return time.perf_counter() - start

def evaluate(model, test_loader):
    model.eval()
    correct, total = 0, 0
    inference_time = 0
    metric = MulticlassConfusionMatrix(num_classes=num_classes).to(device)

    total_input_spikes = 0
    spikes_per_layer = [0] * len(model.lif_layers)
    elements_per_layer = [0] * len(model.lif_layers)
    ac_ops_total = 0

    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)

            # start timer
            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()

            # convert static images into spikes
            spike_data = get_spikes(data)

            # call model: [spk_lif1, spk_lif2, ..., spk_out]
            spikes = model(spike_data)

            # track inference time
            if device.type == 'cuda': torch.cuda.synchronize()
            inference_time += time.perf_counter() - start

            # calculate results from the final layer
            spk_sum = spikes[-1].sum(dim=0)
            _, predicted = spk_sum.max(1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            metric.update(predicted, targets)

            # compute energy metrics
            ac_ops_total += spike_data.sum().item() * model.fc_layers[0].out_features

            for i in range(len(model.lif_layers)):
                spk = spikes[i]
                num_spikes = spk.sum().item()

                spikes_per_layer[i] += num_spikes
                elements_per_layer[i] += spk.numel()

                if i < len(model.lif_layers) - 1:
                    ac_ops_total += num_spikes * model.fc_layers[i+1].out_features

    inf_time_per_image = inference_time / total
    confusion_matrix = metric.compute()
    accuracy = 100 * correct / total
    per_class_acc = confusion_matrix.diag() / (confusion_matrix.sum(dim=1) + 1e-8)

    spikes_total = sum(spikes_per_layer)
    elements_total = sum(elements_per_layer)
    sparsity_global = 1.0 - (spikes_total / elements_total)

    # spike overhead
    energy_total = ac_ops_total * E_AC + (spikes_total * E_spike)
    energy_per_image = energy_total / total

    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Total inference time: {inference_time:.4f} s")
    print(f"Inference time: {inf_time_per_image * 1000:.4f} ms\n")

    print(f"Global sparsity: {sparsity_global * 100:.2f}%")
    print(f"Energy per image: {energy_per_image:.4f} pJ")
    print(f"Average AC ops per image: {ac_ops_total / total:.2f}")
    print("Model size (#parameters):", count_params(model))

    for i, lif in enumerate(model.lif_layers):
        print(f"\n--- LIF {i+1} ---")
        sparsity_lif = 1.0 - (spikes_per_layer[i] / elements_per_layer[i])
        firing_rate = spikes_per_layer[i] / elements_per_layer[i]
        print(f"Sparsity: {sparsity_lif * 100:.2f}%")
        print(f"Spikes per image: {spikes_per_layer[i] / total:.2f}")
        print(f"Firing rate: {firing_rate:.4f}")


    print(f"\nPer-class accuracy:\n{per_class_acc}")
    print(f"Confusion matrix:\n", confusion_matrix)

def main():
    torch.manual_seed(340)
    _, _, train_loader, test_loader = init_data()
    all_layers = hidden_config + [num_classes]

    # Initialize model
    print(f"\n--- {dset} SNN model: {spike_strategy} coding, num_steps={num_steps}, hidden_neurons={hidden_config}, batch_size={batch_size}, num_classes={num_classes}, device={device} ---\n")
    model = SimpleSNN(hidden_sizes=all_layers).to(device)

    # Train model
    training_time = train(model, train_loader)
    print(f"Training time: {training_time:.2f} s")

    # saving the trained model
    if save_model:
        directory = Path("models")
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), snn_model_path)

    # Evaluate model
    print(f"\n--- Evaluation ---")
    evaluate(model, test_loader)

if __name__ == "__main__":
    main()