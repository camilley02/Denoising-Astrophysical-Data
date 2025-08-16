from collections import defaultdict
from metrics import pnsr, ssim, accuracy_voxel
import torch.nn as nn
import torch
import numpy as np
from utils import normalize_map

def metrics_batch(
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        config: dict,
        max_val: float,
        threshold: float,
    )-> dict:
    """
    Compute the metrics associated with this batch.
    The metrics are:
        - MSELoss/MSE
        - PNSR
        - SSIM
        - Accuracy

    Args
    ----
        model (nn.Module): The model to train.
        inputs (torch.Tensor): Batch of noised images.
            Shape of [batch_size, 1, depth, height, width]. (1 is the number of channels)
        targets (torch.Tensor): Batch of clean images.
            Shape of [batch_size, 1, depth, height, width].
        config (dict): configuration of the model.
        max_val (float): maximum value of the data.
        threshold (float) : threshold for accuracy computing.

    Output
    ------
        metrics: Dictionnary containing evaluated metrics on this batch.
    """
    device = config['device']
    loss_fn = config['loss'].to(device)
    metrics = dict()

    inputs, targets = inputs.to(device), targets.to(device)
    targets_map = torch.nansum(targets, 2, keepdim=False)

    # Loss
    pred_cube, pred_map = model(inputs)
    targets_map = normalize_map(targets_map)
    pred_map = normalize_map(pred_map)
    metrics['loss_cube'] = loss_fn(pred_cube, targets)
    metrics['loss_map'] = loss_fn(pred_map, targets_map)
    metrics['pnsr_cube'] = pnsr(metrics['loss_cube'], max_val=max_val)  # Assuming normalized images between 0 and 1
    metrics['pnsr_map'] = pnsr(metrics['loss_map'], max_val=max_val)  # Assuming normalized images between 0 and 1
    metrics['ssim_cube'] = ssim(pred_cube, targets, data_range=max_val)  # Assuming normalized images between 0 and 1
    metrics['ssim_map'] = ssim(pred_map, targets_map, data_range=max_val)  # Assuming normalized images between 0 and 1
    metrics['accuracy_cube'] = accuracy_voxel(pred_cube, targets, threshold=threshold)
    metrics['accuracy_map'] = accuracy_voxel(pred_map, targets_map, threshold=threshold)

    return metrics

def eval_model(model, dataloader, config: dict, max_value, threshold) -> dict:
    """
    Evaluate the model on the given dataloader.
    """
    logs = defaultdict(list)

    model.eval()

    with torch.no_grad():
        for input, target in dataloader:
            metrics = metrics_batch(model, input, target, config, max_value, threshold)
            for name, value in metrics.items():
                #  If value is a tensor we need to take .item(), else not
                if hasattr(value, "cpu"):
                    logs[name].append(value.cpu().item())
                else:
                    logs[name].append(value)

        
        for name, values in logs.items():
            logs[name] = np.mean(values)
    return logs