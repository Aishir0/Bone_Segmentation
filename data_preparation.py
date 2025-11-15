import os
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

base_dir = "data"
xrays_dir = os.path.join(base_dir, "xrays")
masks_dir = os.path.join(base_dir, "masks")
csv_dir = os.path.join(base_dir, "CSVs")
os.makedirs(csv_dir, exist_ok=True)

xrays = sorted(os.listdir(xrays_dir))
masks = set(os.listdir(masks_dir))

data = []
for xray in xrays:
    xray_path = os.path.join(xrays_dir, xray)
    mask_path = os.path.join(masks_dir, xray) if xray in masks else None
    data.append({"xrays": xray_path, "masks": mask_path})

dataset = pd.DataFrame(data)
dataset_path = os.path.join(csv_dir, "dataset.csv")
dataset.to_csv(dataset_path, index=False)
print(f"✅ Created {dataset_path} with {len(dataset)} samples")

test_data = dataset[dataset["masks"].isna()]
train_val_data = dataset[~dataset["masks"].isna()]

train_data, val_data = train_test_split(train_val_data, test_size=0.2, random_state=42)

train_path = os.path.join(csv_dir, "train.csv")
val_path = os.path.join(csv_dir, "val.csv")
test_path = os.path.join(csv_dir, "test.csv")

train_data.to_csv(train_path, index=False)
val_data.to_csv(val_path, index=False)
test_data.to_csv(test_path, index=False)

print(f"✅ Saved splits: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")

counts = {
    "train": len(train_data),
    "val": len(val_data),
    "test": len(test_data)
}

plt.bar(counts.keys(), counts.values(), color=["#4CAF50", "#FFC107", "#03A9F4"])
plt.title("Dataset Split Counts")
plt.ylabel("Number of Samples")

chart_path = os.path.join(csv_dir, "split_counts.png")
plt.savefig(chart_path, bbox_inches="tight")
plt.close()
print(f"✅ Saved bar chart to {chart_path}")
