import os
import torch

data_dir = "/root/autodl-tmp/data/offline_distill/train"

files = sorted([os.path.join(data_dir, x) for x in os.listdir(data_dir) if x.endswith(".pt")])

for path in files[:50]:
    sample = torch.load(path, map_location="cpu")
    for k, v in sample.items():
        if torch.is_tensor(v):
            if torch.isnan(v).any():
                print("NaN found:", path, k)
            if torch.isinf(v).any():
                print("Inf found:", path, k)

print("done")