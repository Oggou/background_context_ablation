import math
import numpy as np
import torch
from torch import nn

def normalization(x, fit, weights):
    selected = x[fit].astype(np.float64)
    mean = np.einsum('n,ntd->d', weights, selected) / selected.shape[1]
    second = np.einsum('n,ntd->d', weights, selected * selected) / selected.shape[1]
    std = np.sqrt(np.maximum(second - mean * mean, 1e-06))
    return (mean.astype(np.float32), std.astype(np.float32))

class FrameHead(nn.Module):

    def __init__(self, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(512, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

def predict(model, x, batch_size):
    model.eval()
    means, maxima = ([], [])
    with torch.inference_mode():
        for offset in range(0, len(x), batch_size):
            probability = torch.sigmoid(model(x[offset:offset + batch_size]))
            means.append(probability.mean(1).cpu().numpy())
            maxima.append(probability.max(1).values.cpu().numpy())
    return {'mean': np.concatenate(means), 'max': np.concatenate(maxima)}

def threshold_for_recall(y, probability, target):
    positive = np.sort(probability[y == 1])
    if not len(positive):
        raise ValueError('No positive calibration examples.')
    return float(positive[len(positive) - int(math.ceil(target * len(positive)))])

def auc(y, probability):
    positive = y == 1
    n_positive, n_negative = (int(positive.sum()), int((~positive).sum()))
    if not n_positive or not n_negative:
        return None
    _, inverse, counts = np.unique(probability, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    tied_rank = upper - (counts - 1) / 2
    ranks = tied_rank[inverse]
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))
