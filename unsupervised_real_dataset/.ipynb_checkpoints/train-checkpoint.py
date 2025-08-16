import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
import torch
import numpy as np
from utils import plot_volume_tensor
import random
import torch.nn as nn
from metrics import pnsr, ssim, accuracy_voxel

def noise2self_metrics_batch(
        model: nn.Module,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        config: dict,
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

    Output
    ------
        metrics: Dictionnary containing evaluated metrics on this batch.
    """
    device = config['device']
    loss_fn = config['loss']
    metrics = dict()

    inputs, targets = inputs.to(device), targets.to(device)

    # Loss
    outputs = model(inputs)
    metrics['loss'] = loss_fn(outputs, targets)
    metrics['pnsr'] = pnsr(metrics['loss'], max_val=1.0)  # Assuming normalized images between 0 and 1
    metrics['ssim'] = ssim(outputs, targets, data_range=1.0)  # Assuming normalized images between 0 and 1
    metrics['accuracy'] = accuracy_voxel(outputs, targets, threshold=0.01)

    return metrics

def noise2self_eval(model, dataloader, config: dict) -> dict:
    """
    Evaluate the model on the given dataloader.
    """
    logs = defaultdict(list)

    model.eval()

    with torch.no_grad():
        for input in dataloader:
            target = input.clone()  # In Noise2Self, targets are the same as inputs
            metrics = noise2self_metrics_batch(model, input, target, config)
            for name, value in metrics.items():
                #  If value is a tensor we need to take .item(), else not
                if hasattr(value, "cpu"):
                    logs[name].append(value.cpu().item())
                else:
                    logs[name].append(value)

        
        for name, values in logs.items():
            logs[name] = np.mean(values)
    return logs

def noise2self_train(model, trainloader, valloader, config, optimizer, criterion):
    """
    ...docstring inchangée...
    """
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "train_ssim": [],
        "train_pnsr": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_ssim": [],
        "val_pnsr": [],
    }

    patch_size = config.get("patch_size", 3)  # à définir dans ton config_unet ou config
    for epoch in tqdm(range(config['nb_epochs']), desc="Epochs"):
        model.train()
        total_loss = 0
        for inputs in trainloader:
            inputs = inputs.to(config['device'])
            targets = inputs.clone()  # In Noise2Self, targets are the same as inputs
            predictions = model(inputs)
            # Choix aléatoire des phases pour chaque batch
            phase_x = random.randint(0, patch_size-1)
            phase_y = random.randint(0, patch_size-1)
            phase_z = random.randint(0, patch_size-1)
            loss = criterion(predictions, targets, patch_size, phase_x, phase_y, phase_z)
            total_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_logs = eval_model(model, trainloader, config, max_value=1.0, threshold = 0.01)
        val_logs = eval_model(model, valloader, config, max_value=1.0, threshold = 0.01)

        # Stockage pour les courbes
        history["train_loss"].append(train_logs["loss"])
        history["train_accuracy"].append(train_logs["accuracy"])
        history["train_ssim"].append(train_logs["ssim"])
        history["train_pnsr"].append(train_logs["pnsr"])
        history["val_loss"].append(val_logs["loss"])
        history["val_accuracy"].append(val_logs["accuracy"])
        history["val_ssim"].append(val_logs["ssim"])
        history["val_pnsr"].append(val_logs["pnsr"])

        # Affichage visuel optionnel
        if epoch < 10 and epoch % 5 ==0:
            with torch.no_grad():
                inputs = next(iter(valloader))
                outputs = model(inputs.to(config['device'])).cpu()
                print(inputs[1, 0, 16, 16, :10])
                print(outputs[1, 0, 16, 16, :10])
                plot_volume_tensor(inputs[0], threshold=0.01, title=f"Entrée bruitée (epoch {epoch+1})")
                plot_volume_tensor(outputs[0], threshold=0.01, title=f"Sortie prédite (epoch {epoch+1})")

        if epoch >= 10 and epoch % 5 ==0:
            with torch.no_grad():
                inputs = next(iter(valloader))
                outputs = model(inputs.to(config['device'])).cpu()
                print(inputs[1, 0, 16, 16, :10])
                print(outputs[1, 0, 16, 16, :10])
                plot_volume_tensor(inputs[0], threshold=0.5, title=f"Entrée bruitée (epoch {epoch+1})")
                plot_volume_tensor(outputs[0], threshold=0.5, title=f"Sortie prédite (epoch {epoch+1})")


    return history