"""Evaluation metrics."""

import math

import numpy as np
import torch


def phm_score(y_pred, y_true):
    """Mean PHM 2012 challenge score; 1 is a perfect prediction.

    Late predictions (negative percent error) are penalised harder than early ones.

    Args:
        y_pred: Predicted RUL tensor.
        y_true: True RUL tensor of the same shape.
    """
    error = 100 * (y_true - y_pred) / torch.clamp(y_true, min=1e-7)  # percent error
    accuracy = torch.where(error <= 0, torch.exp(-math.log(0.5) * error / 5), torch.exp(math.log(0.5) * error / 20))
    return torch.mean(accuracy)


def group_by_bearing(pred, true, bearing_ids, bearings):
    """Group predictions per bearing and sort them in time order (true RUL descending).

    Args:
        pred: Predicted scaled RUL, 1D tensor.
        true: True scaled RUL, 1D tensor.
        bearing_ids: Bearing number of every sample, 1D tensor.
        bearings: Bearings to keep.

    Returns:
        Dict ``{bearing: (pred, true)}`` of numpy arrays.
    """
    grouped = {}
    for b in bearings:
        mask = bearing_ids == b
        p, t = pred[mask].numpy(), true[mask].numpy()
        order = np.flip(np.argsort(t))
        grouped[b] = (p[order], t[order])
    return grouped


def last_cycle_values(grouped, last_index):
    """Return predicted and true RUL at the cut point of every test bearing as two arrays."""
    pred = np.array([grouped[b][0][last_index[b]] for b in grouped])
    true = np.array([grouped[b][1][last_index[b]] for b in grouped])
    return pred, true
