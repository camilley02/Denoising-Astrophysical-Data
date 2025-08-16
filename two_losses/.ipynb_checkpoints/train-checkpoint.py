import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import numpy as np
from utils import plot_volume_tensor, plot_map, normalize_map
from real_dataset_2_losses.eval import eval_model 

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
        "map_train_loss" : [],
        "map_train_accuracy" : [],
        "map_train_ssim" : [],
        "map_train_pnsr" : [],
        "map_val_loss" : [],
        "map_val_accuracy" : [],
        "map_val_ssim" : [],
        "map_val_pnsr" : [],
    }

    for epoch in tqdm(range(config['nb_epochs']), desc="Epochs"):
        model.train()
        total_loss = 0
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(config['device']), targets.to(config['device'])
            pred_cube, pred_deep_frame = model(inputs)
            loss_cube = criterion(pred_cube, targets) #Mettre deux criterion différents pour cube et deep_frame éventuellement
            targets_deep_frame = torch.nansum(targets, 2, keepdim=False)
            #pred_deep_frame = normalize_map(pred_deep_frame) #mauvaise normalisation
            #targets_deep_frame = normalize_map(targets_deep_frame)
            loss_deep_frame = criterion(pred_deep_frame, targets_deep_frame)
            loss = loss_cube + loss_deep_frame
            total_loss += loss.item() # Eventuellement ajouter un alpha pour pondérer
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_logs = eval_model(model, trainloader, config, max_value=1.0, threshold = 0.01)
        val_logs = eval_model(model, valloader, config, max_value=1.0, threshold = 0.01)

        # Stockage pour les courbes
        history["train_loss"].append(train_logs["loss_cube"])
        history["train_accuracy"].append(train_logs["accuracy_cube"])
        history["train_ssim"].append(train_logs["ssim_cube"])
        history["train_pnsr"].append(train_logs["pnsr_cube"])
        
        history["map_train_loss"].append(train_logs["loss_map"])
        history["map_train_accuracy"].append(train_logs["accuracy_map"])
        history["map_train_ssim"].append(train_logs["ssim_map"])
        history["map_train_pnsr"].append(train_logs["pnsr_map"])
        
        history["val_loss"].append(val_logs["loss_cube"])
        history["val_accuracy"].append(val_logs["accuracy_cube"])
        history["val_ssim"].append(val_logs["ssim_cube"])
        history["val_pnsr"].append(val_logs["pnsr_cube"])
        
        history["map_val_loss"].append(val_logs["loss_map"])
        history["map_val_accuracy"].append(val_logs["accuracy_map"])
        history["map_val_ssim"].append(val_logs["ssim_map"])
        history["map_val_pnsr"].append(val_logs["pnsr_map"])

        # Affichage visuel optionnel
        if epoch < 50 and epoch % 5 ==0:
            with torch.no_grad():
                inputs, targets = next(iter(valloader))
                inputs_map = torch.nansum(inputs, 2, keepdim=False) 
                targets_map = torch.nansum(targets, 2, keepdim=False) 
                outputs_cube, outputs_map = model(inputs.to(config['device']))
                outputs_cube = outputs_cube.cpu()
                outputs_map = outputs_map.cpu()
                plot_volume_tensor(inputs[0], threshold=0.01, title=f"Entrée bruitée (epoch {epoch+1})")
                plot_volume_tensor(outputs_cube[0], threshold=0.01, title=f"Sortie prédite (epoch {epoch+1})")
                plot_volume_tensor(targets[0], threshold=0.01, title=f"Volume propre (epoch {epoch+1})")
                #inputs_map = normalize_map(inputs_map)
                #outputs_map = normalize_map(outputs_map)
                #targets_map = normalize_map(targets_map)
                plot_map(inputs_map[0], title=f"Carte d'entrée bruitée (epoch {epoch+1})")
                plot_map(outputs_map[0], title=f"Sortie prédite (epoch {epoch+1})")
                plot_map(targets_map[0], title=f"Carte propre (epoch {epoch+1})")

        if epoch >= 50 and epoch % 20 ==0:
            with torch.no_grad():
                inputs, targets = next(iter(valloader))
                inputs_map = torch.nansum(inputs, 2, keepdim=False) 
                targets_map = torch.nansum(targets, 2, keepdim=False) 
                outputs_cube, outputs_map = model(inputs.to(config['device']))
                outputs_cube = outputs_cube.cpu()
                outputs_map = outputs_map.cpu()
                plot_volume_tensor(inputs[0], threshold=0.2, title=f"Entrée bruitée (epoch {epoch+1})")
                plot_volume_tensor(outputs_cube[0], threshold=0.2, title=f"Sortie prédite (epoch {epoch+1})")
                plot_volume_tensor(targets[0], threshold=0.2, title=f"Volume propre (epoch {epoch+1})")
                #inputs_map = normalize_map(inputs_map)
                #outputs_map = normalize_map(outputs_map)
                #targets_map = normalize_map(targets_map)
                plot_map(inputs_map[0], title=f"Carte d'entrée bruitée (epoch {epoch+1})")
                plot_map(outputs_map[0], title=f"Sortie prédite (epoch {epoch+1})")
                plot_map(targets_map[0], title=f"Carte propre (epoch {epoch+1})")

    return history