

import os

import numpy as np
import torch


def longest_run_midpoint(binary):

    index = np.flatnonzero(binary)
    if index.size == 0:
        return -1
    runs = np.split(index, np.where(np.diff(index) > 1)[0] + 1)
    run = max(runs, key=len)
    return int(run[0] + len(run) // 2 + 1)


def load_split(data_dir, split):
  
    data = np.load(os.path.join(data_dir, f"{split}_data.npy"), mmap_mode="r")
    labels = np.load(os.path.join(data_dir, f"{split}_labels.npy"), mmap_mode="r")
    waveforms = np.asarray(data, dtype=np.float32)[..., 0]
    labels = np.asarray(labels, dtype=np.float32)
    centers = np.array([longest_run_midpoint(row == 1) for row in labels])
    return waveforms, labels, centers


def decode_picks(probability):
    
    return np.array([longest_run_midpoint(prob > 0.5) for prob in probability],
                    dtype=np.int64)


def hit_rate(picks, centers, tolerance=25):
 
    valid = picks >= 0
    return float((valid & (np.abs(picks - centers) <= tolerance)).mean())


@torch.no_grad()
def predict_probability(model, waveforms, batch_size=64, device="cuda", amp=False):
  
    model.eval()
    outputs = []
    autocast = torch.autocast("cuda", dtype=torch.float16, enabled=amp)
    for start in range(0, len(waveforms), batch_size):
        batch = torch.from_numpy(np.array(waveforms[start:start + batch_size])).to(device).unsqueeze(-1)
        with autocast:
            logits = model(batch)
        outputs.append(torch.softmax(logits.float(), dim=-1)[..., 1].cpu().numpy())
    return np.concatenate(outputs)


def set_seed(seed):
  
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model):
   
    return sum(p.numel() for p in model.parameters() if p.requires_grad)