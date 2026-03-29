import random
import matplotlib.pyplot as plt

from dataloader import HandGesturePointCloudDataset, CLASS_NAMES
from tutorial_utils import plot_pcd_numpy

# ===== 参数 =====
ROOT = "dataset"
NUM_SHOW = 8

dataset = HandGesturePointCloudDataset(
    root_dir=ROOT,
    split="val",
    num_points=1024,
    augment=False,
)

indices = random.sample(range(len(dataset)), NUM_SHOW)

plt.figure(figsize=(12, 8))

for i, idx in enumerate(indices):
    points, label = dataset[idx]

    plt.subplot(2, 4, i + 1)
    plot_pcd_numpy(points.numpy(), CLASS_NAMES[label])

plt.tight_layout()
plt.show()