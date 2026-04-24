import torch
from torchvision import datasets, transforms
from snntorch import utils
from torch.utils.data import DataLoader
from snntorch import spikegen

import matplotlib.pyplot as plt
import snntorch.spikeplot as splt
from IPython.display import HTML

# hyperparameters
data_path = './data'
batch_size = 128
num_steps = 100


# Define a transform
transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0,), (1,))
])

mnist_train = datasets.MNIST(data_path, train=True, download=True, transform=transform)
train_loader = DataLoader(mnist_train, batch_size=batch_size, shuffle=False)

# get 6000 images
# subset = 10
# mnist_train = utils.data_subset(mnist_train, subset)
# print(f"The size of mnist_train is {len(mnist_train)}")



# get image of '5'
idx_of_5 = torch.where(mnist_train.targets == 8)[0]
sample_idx = idx_of_5[5]
digit_5_img, label = mnist_train[sample_idx]

# add a batch dimension [1, 1, 28, 28] for spikegen
digit_5_img = digit_5_img.unsqueeze(0)

# path to ffmpeg
plt.rcParams['animation.ffmpeg_path'] = "C:\\ffmpeg\\bin\\ffmpeg.exe"

ani_folder = "animations/"

# ---- rate coding 1 ----
print(f"--- Rate coding ---")
spike_data = spikegen.rate(digit_5_img, num_steps=num_steps)
spike_data_sample = spike_data[:, 0, 0, :, :]
print(f"Target label: {label}")
print(f"Spike data shape: {spike_data_sample.size()}")
# fig, ax = plt.subplots()
# anim = splt.animator(spike_data_sample, fig, ax)
# anim.save(f"{ani_folder}spike_rate_test1.gif", writer='ffmpeg')
# print("Animation saved as spike_rate_test1.mp4")

# ---- rate coding 2 ----
print(f"--- Rate coding gain=0.25 ---")
spike_data = spikegen.rate(digit_5_img, num_steps=num_steps, gain=0.25)
spike_data_sample = spike_data[:, 0, 0, :, :]
print(f"Target label: {label}")
print(f"Spike data shape: {spike_data_sample.size()}")
# fig, ax = plt.subplots()
# anim = splt.animator(spike_data_sample, fig, ax)
# anim.save(f"{ani_folder}spike_rate_test2.gif", writer='ffmpeg')
# print("Animation saved as spike_rate_test2.mp4")

# raster plot - rate coding
fig = plt.figure(facecolor="w", figsize=(10, 5))
ax = fig.add_subplot(111)
splt.raster(spike_data_sample.view(num_steps, -1), ax, c="black")
plt.title("Input Layer")
plt.xlabel("Time step")
plt.ylabel("Neuron Number")
plt.show()

# ---- latency coding ----
print(f"--- Latency coding ---")
spike_data = spikegen.latency(digit_5_img, num_steps=100, tau=5, threshold=0.01, clip=True, normalize=True, linear=True)
spike_data_sample = spike_data[:, 0, 0, :, :]
print(f"Target label: {label}")
print(f"Spike data shape: {spike_data_sample.size()}")
# fig, ax = plt.subplots()
# anim = splt.animator(spike_data_sample, fig, ax)
# anim.save(f"{ani_folder}spike_latency_test.gif", writer='ffmpeg')
# print("Animation saved as spike_latency_test.mp4")

fig = plt.figure(facecolor="w", figsize=(10, 5))
ax = fig.add_subplot(111)
splt.raster(spike_data_sample.view(num_steps, -1), ax, c="black")
plt.title("Input Layer")
plt.xlabel("Time step")
plt.ylabel("Neuron Number")
plt.show()
