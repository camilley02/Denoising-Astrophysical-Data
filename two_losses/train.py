from tqdm import tqdm
import torch
from utils import plot_volume_tensor, plot_map, normalize_map
from two_losses.eval import eval_model 
from torch.amp import autocast, GradScaler
from metrics import pnsr, ssim, accuracy_voxel
from collections import defaultdict

def train_model(model, trainloader, valloader, config, optimizer, criterion):
    """
    Train the model on the training set and evaluate it on the train and validation set with the metrics.

    Args:
    ----
        model (nn.Module): The model to train.
        trainloader (DataLoader): DataLoader for the training set.
        valloader (DataLoader): DataLoader for the validation set.
        config (dict): Configuration dictionary containing parameters like device, number of epochs, etc.
        optimizer (torch.optim.Optimizer): Optimizer to use for training.
        criterion (nn.Module): Loss function to use for training.
    Returns:
    ------
        history (dict): Dictionary containing training and validation metrics for each epoch.
    """
    history = {
        "train_loss_cube": [],
        "train_accuracy_cube": [],
        "train_ssim_cube": [],
        "train_pnsr_cube": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_ssim": [],
        "val_pnsr": [],
        "train_loss_map" : [],
        "train_accuracy_map" : [],
        "train_ssim_map" : [],
        "train_pnsr_map" : [],
        "map_val_loss" : [],
        "map_val_accuracy" : [],
        "map_val_ssim" : [],
        "map_val_pnsr" : [],
    }


    """
    # If you want to remove gradient accumulation

    for epoch in tqdm(range(config['nb_epochs']), desc="Epochs"):
        model.train()
        total_loss = 0
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(config['device']), targets.to(config['device'])
            pred_cube, pred_map = model(inputs)
            loss_cube = criterion(pred_cube, targets) 
            targets_map = torch.sum(targets, 2, keepdim=False)
            #pred_map = normalize_map(pred_map) # Check normalisation function 
            #targets_map = normalize_map(targets_map)
            loss_map = criterion(pred_map, targets_map)
            loss = loss_cube + loss_map
            total_loss += loss.item() # Possibility of adding a weighting factor alpha
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    """
    
    scaler = GradScaler(device=config['device'])
    accum_steps = 4  # Simulate a larger batch_size (4x)

    for epoch in tqdm(range(config['nb_epochs']), desc="Epochs"):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        logs = defaultdict(list)
    
        for step, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(config['device']), targets.to(config['device'])

            # Forward pass with mixed precision and gradient accumulation
            # AMP : mixed precision (cast floating point to half precision to save memory)
            # Gradient accumulation : accumulate gradients over several batches before updating the model (simulating a larger batch size)
            with autocast(device_type=config['device']):  
                pred_cube, pred_map = model(inputs)
    
                # Loss 1 : Cube
                loss_cube = criterion(pred_cube, targets)
    
                # Loss 2 : Emission map
                targets_map = torch.sum(targets, dim=2, keepdim=False)
                loss_map = criterion(pred_map, targets_map)

                # Total loss
                loss = (1*loss_cube + loss_map) / accum_steps  # Normalisation

            scaler.scale(loss).backward()

            # Apply step every `accum_steps` batches
            if (step + 1) % accum_steps == 0 or (step + 1) == len(trainloader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
    
            total_loss += loss.item() * accum_steps  # Multiply by accum_steps to get the true total loss for the batch

            # Compute metrics on trainset
            with torch.no_grad():
                targets_map = torch.sum(targets, dim=2, keepdim=False)
                pred_map = torch.sum(pred_cube, dim=2, keepdim=False)
                pred_map = normalize_map(pred_map)
                targets_map = normalize_map(targets_map)
    
                loss_cube_val = criterion(pred_cube, targets)
                loss_map_val = criterion(pred_map, targets_map)
                
                logs["loss_cube"].append(loss_cube_val)
                logs["loss_map"].append(loss_map_val)
    
                logs["pnsr_cube"].append(pnsr(loss_cube_val, max_val=1.0))
                logs["pnsr_map"].append(pnsr(loss_map_val, max_val=1.0))
                
                # Disable autocast for metrics to avoid issues with mixed precision
                with autocast(config['device'], enabled=False):
                    logs["ssim_cube"].append(ssim(pred_cube.float(), targets.float(), data_range=1.0))
                    logs["ssim_map"].append(ssim(pred_map.float(), targets_map.float(), data_range=1.0))
    
                logs["accuracy_cube"].append(accuracy_voxel(pred_cube, targets, threshold=0.01))
                logs["accuracy_map"].append(accuracy_voxel(pred_map, targets_map, threshold=0.01))

        # Mean metrics at the end of the epoch
        for key in logs:
            history[f"train_{key}"].append(torch.stack(logs[key]).mean().item())
        
        val_logs = eval_model(model, valloader, config, max_value=1.0, threshold = 0.01)
    
        history["val_loss"].append(val_logs["loss_cube"])
        history["val_accuracy"].append(val_logs["accuracy_cube"])
        history["val_ssim"].append(val_logs["ssim_cube"])
        history["val_pnsr"].append(val_logs["pnsr_cube"])
        
        history["map_val_loss"].append(val_logs["loss_map"])
        history["map_val_accuracy"].append(val_logs["accuracy_map"])
        history["map_val_ssim"].append(val_logs["ssim_map"])
        history["map_val_pnsr"].append(val_logs["pnsr_map"])

        # Optional visual display with different plot thresholds
        if epoch < 50 and epoch % 20 ==0:
            with torch.no_grad():
                inputs, targets = next(iter(valloader))
                inputs_map = torch.sum(inputs, 2, keepdim=False) 
                targets_map = torch.sum(targets, 2, keepdim=False) 
                outputs_cube, outputs_map = model(inputs.to(config['device']))
                outputs_cube = outputs_cube.cpu()
                outputs_map = outputs_map.cpu()
                plot_volume_tensor(inputs[0], threshold=0.01, title=f"Entrée bruitée (epoch {epoch+1})")
                plot_volume_tensor(outputs_cube[0], threshold=0.01, title=f"Sortie prédite (epoch {epoch+1})")
                plot_volume_tensor(targets[0], threshold=0.01, title=f"Volume propre (epoch {epoch+1})")
                plot_map(inputs_map[0], title=f"Carte d'entrée bruitée (epoch {epoch+1})")
                plot_map(outputs_map[0], title=f"Sortie prédite (epoch {epoch+1})")
                plot_map(targets_map[0], title=f"Carte propre (epoch {epoch+1})")
    
        if epoch >= 50 and epoch % 20 ==0:
            with torch.no_grad():
                inputs, targets = next(iter(valloader))
                inputs_map = torch.sum(inputs, 2, keepdim=False) 
                targets_map = torch.sum(targets, 2, keepdim=False) 
                outputs_cube, outputs_map = model(inputs.to(config['device']))
                outputs_cube = outputs_cube.cpu()
                outputs_map = outputs_map.cpu()
                plot_volume_tensor(inputs[0], threshold=0.2, title=f"Entrée bruitée (epoch {epoch+1})")
                plot_volume_tensor(outputs_cube[0], threshold=0.2, title=f"Sortie prédite (epoch {epoch+1})")
                plot_volume_tensor(targets[0], threshold=0.2, title=f"Volume propre (epoch {epoch+1})")
                plot_map(inputs_map[0], title=f"Carte d'entrée bruitée (epoch {epoch+1})")
                plot_map(outputs_map[0], title=f"Sortie prédite (epoch {epoch+1})")
                plot_map(targets_map[0], title=f"Carte propre (epoch {epoch+1})")
        
    return history