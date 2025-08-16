from collections import defaultdict
from metrics import pnsr, ssim, accuracy_voxel
import torch.nn as nn
import torch
from utils import normalize_map
from real_dataset.config import config_dataset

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

    targets_map = torch.sum(targets, 2, keepdim=False)

    # Forward pass
    pred_cube, pred_map = model(inputs)

    # Normalization of the maps
    targets_map = normalize_map(targets_map)
    pred_map = normalize_map(pred_map)

    # Metrics computing
    metrics['loss_cube'] = loss_fn(pred_cube, targets)
    metrics['loss_map'] = loss_fn(pred_map, targets_map)
    metrics['pnsr_cube'] = pnsr(metrics['loss_cube'], max_val=max_val)  # Assuming normalized images between 0 and 1
    metrics['pnsr_map'] = pnsr(metrics['loss_map'], max_val=max_val)  # Assuming normalized images between 0 and 1
    metrics['ssim_cube'] = ssim(pred_cube, targets, data_range=max_val)  # Assuming normalized images between 0 and 1
    metrics['ssim_map'] = ssim(pred_map, targets_map, data_range=max_val)  # Assuming normalized images between 0 and 1
    metrics['accuracy_cube'] = accuracy_voxel(pred_cube, targets, threshold=threshold)
    metrics['accuracy_map'] = accuracy_voxel(pred_map, targets_map, threshold=threshold)

    return metrics

def eval_model(model, dataloader, config: dict, max_value, threshold, max_batches=None) -> dict:
    """
    Evaluate the model on the given dataloader.
    Args:
    ----
        model (nn.Module): The model to evaluate.
        dataloader (torch.utils.data.DataLoader): Dataloader for the evaluation dataset.
        config (dict): Configuration dictionary containing the device and loss function.
        max_value (float): Maximum value of the data for normalization.
        threshold (float): Threshold for accuracy computation.
        max_batches (int, optional): Maximum number of batches to evaluate.
    Returns:
    -------
        logs (dict): Dictionary containing the average metrics over the evaluated batches.
        The keys are the metric names and the values are the average values of those metrics.
    """
    if max_batches is None:
        max_batches = int(0.1 * config_dataset['n_samples'])

    logs = defaultdict(list)
    model.eval()
    device = config['device']
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(dataloader):

            if max_batches is not None and i >= max_batches:
                break

            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            metrics = metrics_batch(model, inputs, targets, config, max_value, threshold)

            # Logging
            for name, value in metrics.items():
                logs[name].append(value)

    # Final averaging of metrics
    for name, values in logs.items():
        stacked = torch.stack(values)  # [num_batches]
        logs[name] = stacked.mean().cpu().item()
    return logs