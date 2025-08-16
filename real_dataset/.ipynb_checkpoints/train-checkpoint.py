import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
from utils import plot_volume_tensor
from eval import eval_model 

def train_model(model, trainloader, valloader, config, optimizer, criterion):
    """
    Train the model on the training set and evaluate it on the validation set with the metrics.

    Args:
    ----
        model (nn.Module): The model to train.
        trainloader (DataLoader): DataLoader for the training set.
        valloader (DataLoader): DataLoader for the validation set.
        config (dict): Configuration dictionary containing parameters like device, number of epochs, etc.
        optimizer (torch.optim.Optimizer): Optimizer to use for training.
        criterion (nn.Module): Loss function to use for training.
        plot_volume_tensor (callable, optional): Function to plot volumes during training. Defaults to None.
    Returns:
    ------
        history (dict): Dictionary containing training and validation metrics for each epoch.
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

    for epoch in tqdm(range(config['nb_epochs']), desc="Epochs"):
        model.train()
        total_loss = 0
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(config['device']), targets.to(config['device'])
            predictions = model(inputs)
            loss = criterion(predictions, targets)
            total_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            del predictions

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
        if epoch < 150 and epoch % 50 ==0:
            with torch.no_grad():
                inputs, targets = next(iter(valloader))
                outputs = model(inputs.to(config['device'])).cpu()
                print(inputs[1, 0, 16, 16, :10])
                print(targets[1, 0, 16, 16, :10])
                print(outputs[1, 0, 16, 16, :10])
                plot_volume_tensor(inputs[0], threshold=0.01, title=f"Entrée bruitée (epoch {epoch+1})")
                plot_volume_tensor(outputs[0], threshold=0.01, title=f"Sortie prédite (epoch {epoch+1})")
                plot_volume_tensor(targets[0], threshold=0.01, title=f"Volume propre (epoch {epoch+1})")

        if epoch >= 150 and epoch % 50 ==0:
            with torch.no_grad():
                inputs, targets = next(iter(valloader))
                outputs = model(inputs.to(config['device'])).cpu()
                print(inputs[1, 0, 16, 16, :10])
                print(targets[1, 0, 16, 16, :10])
                print(outputs[1, 0, 16, 16, :10])
                plot_volume_tensor(inputs[0], threshold=0.2, title=f"Entrée bruitée (epoch {epoch+1})")
                plot_volume_tensor(outputs[0], threshold=0.2, title=f"Sortie prédite (epoch {epoch+1})")
                plot_volume_tensor(targets[0], threshold=0.2, title=f"Volume propre (epoch {epoch+1})")

    return history