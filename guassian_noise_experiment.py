import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate, spikegen
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms.v2 import Normalize

# config
ann_model_path = "models/ann_model.pth"
snn_model_path = "models/snn_model.pth"
noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

# Hyperparameters
hidden_neurons = [128]

# SNN parameters
num_steps = 50
beta = 0.95
spike_strategy = 'rate'
E_AC = 0.9
E_spike = 0.1

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

# data: MNIST, FashionMNIST or EMNIST
dset = 'FashionMNIST'
data_path = './data'
batch_size = 128
num_classes = 0
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0,), (1,))
])


# ---------| model definitions |---------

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

class SimpleANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        input_size = 28 * 28

        # Iterate through the hidden layers
        for i in range(len(hidden_neurons)):
            self.layers.append(nn.Linear(input_size, hidden_neurons[i]))
            self.layers.append(nn.ReLU())
            input_size = hidden_neurons[i]

        # final classification layer (no ReLU after this)
        self.layers.append(nn.Linear(input_size, num_classes))

    def forward(self, x):
        x = x.view(-1, 28 * 28)

        for layer in self.layers:
            x = layer(x)

        return x



def init_data():
    global num_classes
    test_dataset = None

    match dset:
        case 'MNIST':
            num_classes = 10
            test_dataset = datasets.MNIST(root=data_path, train=False, download=True, transform=transform)

        case 'FashionMNIST':
            num_classes = 10
            test_dataset = datasets.FashionMNIST(root=data_path, train=False, download=True, transform=transform)

        case 'EMNIST':
            num_classes = 62
            test_dataset = datasets.EMNIST(root=data_path, train=False, split='byclass', download=True, transform=transform)

        case _:
            raise ValueError('dset must be one of "MNIST", "FashionMNIST" or "EMNIST"')

    # loader arguments based on device type
    loader_kwargs = {'batch_size': batch_size, 'pin_memory': True, 'num_workers': 4, 'persistent_workers': True} if device.type == 'cuda' else {'batch_size': batch_size}
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    return test_dataset, test_loader

def add_gaussian_noise(data, mean=0., std=0.1):
    noise = torch.randn_like(data) * std + mean
    noisy_data = data + noise
    return torch.clamp(noisy_data, 0., 1.) # Ensure pixels stay in [0, 1]

def evaluate_ann(model, test_loader):
    model.eval()

    for level in noise_levels:
        total, correct = 0, 0

        with torch.no_grad():
            for data, targets in test_loader:
                data, targets = data.to(device), targets.to(device)

                # add noise
                noisy_data = add_gaussian_noise(data, std=level)

                # forward pass
                output = model(noisy_data)

                # evaluation
                _, predicted = torch.max(output, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()

        accuracy = correct / total * 100
        print(f"Noise level, accuracy (%) = ({level}, {accuracy:.2f})")

def evaluate_snn(model, test_loader):
    model.eval()

    for level in noise_levels:
        total, correct = 0, 0
        ac_ops_total = 0
        total_spikes = 0

        with torch.no_grad():
            for data, targets in test_loader:
                data, targets = data.to(device), targets.to(device)

                # add noise
                noisy_data = add_gaussian_noise(data, std=level)
                # noisy_data = noisy_data.view(noisy_data.size(0), -1)

                # encode spikes
                spike_data = get_spikes(noisy_data)

                # forward pass
                spikes = model(spike_data)

                # evaluation
                spk_sum = spikes[-1].sum(dim=0)
                _, predicted = spk_sum.max(1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()

                # energy metrics
                ac_ops_total += spike_data.sum().item() * model.fc_layers[0].out_features
                for i in range(len(model.lif_layers)):
                    spk = spikes[i]
                    num_spikes = spk.sum().item()
                    total_spikes += num_spikes
                    if i < len(model.lif_layers) - 1:
                        ac_ops_total += num_spikes * model.fc_layers[i + 1].out_features

        accuracy = correct / total * 100
        energy_total = ac_ops_total * E_AC + (total_spikes * E_spike)
        energy_per_image = energy_total / total
        print(f"Noise level, accuracy (%) = ({level}, {accuracy:.2f})")
        # print(f"Noise level, energy  (pJ) = ({level}, {energy_per_image:.4f})")

def get_spikes(data):
    if spike_strategy == 'rate':
        return spikegen.rate(data, num_steps=num_steps, gain=0.25)
    elif spike_strategy == 'latency':
        return spikegen.latency(data, num_steps, tau=5, threshold=0.1, clip=True, normalize=True, linear=True)
    else:
        raise ValueError('spike_strategy must be one of "rate" or "latency"')



# ---------| main |---------
def main():
    _, test_loader = init_data()
    torch.manual_seed(340)

    ann_model = SimpleANN().to(device)
    snn_model = SimpleSNN(hidden_sizes=hidden_neurons + [num_classes]).to(device)

    ann_model.load_state_dict(torch.load(ann_model_path, map_location=device))
    snn_model.load_state_dict(torch.load(snn_model_path, map_location=device))

    ann_model.eval()
    snn_model.eval()

    print("\n----- Testing ANN -----")
    evaluate_ann(ann_model, test_loader)

    print("\n----- Testing SNN -----")
    evaluate_snn(snn_model, test_loader)

if __name__ == "__main__":
    main()