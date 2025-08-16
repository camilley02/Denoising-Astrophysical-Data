# Inference on the test set

import random
import torch
import numpy as np
from metrics import mse, pnsr, ssim, accuracy_voxel
from utils import plot_volume_tensor, plot_map, normalize_map, denormalize
import os
from real_dataset.dataset import DataPair
from tqdm import tqdm

def test_inference(model, testloader, device, save_dir):
    """
    Perform inference on the test set and evaluate the model using MSE, PNSR, SSIM, and voxel-wise accuracy. Plot one example from the test set.
    Args:
    ----
        model (nn.Module): The trained model to evaluate.
        testloader (DataLoader): DataLoader for the test set.
        device (torch.device): Device to perform inference on (CPU or GPU).
    """
    model.eval()  # disable dropout and batch normalization (using for the mean and variance calculated during training) in order to have reproductible results and evaluate the model
    with torch.no_grad():
        #Initialisation
        batch_idx = random.randint(0, len(testloader)-1)

        total_mse = 0.0
        total_ssim = 0.0
        total_accuracy = 0.0
        threshold = 0.01
        nb_batches = 0

        for i, (inputs, targets) in enumerate(testloader):

            nb_batches += 1
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs_cube, outputs_map = model(inputs)

            # plot one example
            if i == batch_idx:
                inputs_plot = inputs.cpu()
                targets_plot = targets.cpu()
                outputs_cube_plot = outputs_cube.cpu()
                outputs_map = outputs_map.cpu()
                inputs_map = torch.nansum(inputs_plot, 2, keepdim=False) 
                targets_map = torch.nansum(targets_plot, 2, keepdim=False)
                inputs_map = normalize_map(inputs_map)
                outputs_map = normalize_map(outputs_map)
                targets_map = normalize_map(targets_map)
                if save_dir is not None:
                    os.makedirs(save_dir, exist_ok=True)
                    plot_volume_tensor(inputs_plot[0], threshold=0.2, title="Entrée bruitée",
                                      savepath=os.path.join(save_dir, "input_noisy.png"))
                    plot_volume_tensor(outputs_cube_plot[0], threshold=0.2, title="Sortie prédite",
                                      savepath=os.path.join(save_dir, "output_denoised.png"))
                    plot_volume_tensor(targets_plot[0], threshold=0.2, title="Volume propre",
                                      savepath=os.path.join(save_dir, "target_clean.png"))
                    plot_map(inputs_map[0], title="Carte d'entrée bruitée",
                                    savepath=os.path.join(save_dir, "input_map_noisy.png"))
                    plot_map(outputs_map[0], title="Sortie prédite",
                            savepath=os.path.join(save_dir, "output_map_denoised.png"))
                    plot_map(targets_map[0], title="Carte propre",
                            savepath=os.path.join(save_dir, "target_map_clean.png"))
                else:
                    plot_volume_tensor(inputs_plot[0], threshold=0.2, title="Entrée bruitée")
                    plot_volume_tensor(outputs_plot[0], threshold=0.2, title="Sortie prédite")
                    plot_volume_tensor(targets_plot[0], threshold=0.2, title="Volume propre")
                    plot_map(inputs_map[0], title="Carte d'entrée bruitée")
                    plot_map(outputs_map[0], title="Sortie prédite")
                    plot_map(targets_map[0], title="Carte propre")
                break
            

            # Calculate MSE for each batch
            mse_value = mse(outputs_cube, targets)
            total_mse += mse_value

            # Calculate SSIM for each batch
            ssim_value = ssim(outputs_cube, targets, data_range=1.0)
            total_ssim += ssim_value

            # Calculate voxel-wise accuracy
            accuracy_value = accuracy_voxel(outputs_cube, targets, threshold=threshold)
            total_accuracy += accuracy_value
            

    # Calculate mean MSE over all batches
    mean_mse = total_mse / nb_batches
    print(f"Mean MSE on the test set : {mean_mse:.4f}")
    
    # Calculate mean PNSR
    pnsr_value = pnsr(mean_mse, max_val=1.0)  # Assuming the pixel values are normalized between 0 and 1
    print(f"Mean PNSR on the test set : {pnsr_value:.4f} dB")

    # Calculate mean SSIM
    mean_ssim = total_ssim / nb_batches
    print(f"Mean SSIM on the test set : {mean_ssim:.4f}")

    # Calculate mean voxel-wise accuracy
    mean_accuracy = total_accuracy / nb_batches
    print(f"Mean voxel-wise accuracy on the test set (binarised, threshold ={threshold}): {mean_accuracy:.4f}")


def infere(model, inputs, device):
    """
    Perform inference on the test set and evaluate the model using MSE, PNSR, SSIM, and voxel-wise accuracy. Plot one example from the test set.
    Args:
    ----
        model (nn.Module): The trained model to evaluate.
        testloader (DataLoader): DataLoader for the test set.
        device (torch.device): Device to perform inference on (CPU or GPU).
    """
    model.eval()  # disable dropout and batch normalization (using for the mean and variance calculated during training) in order to have reproductible results and evaluate the model
    with torch.no_grad():
        inputs = inputs.to(device)
        outputs_cube, outputs_map = model(inputs)
    return outputs_cube, outputs_map
            

def reconstruct_cube(model, cube, device): #ajouter un save_dir pour sauvegarder le cube (et la carte ?)
    #ajouter pour l'adaptation des canaux mettre des zéros si plus de 384 canaux, éventuellement changer le nombre de canaux.
    width, height, depth = cube.shape
    n_x = width // 32
    n_y = height // 32
    margin_x = (width % 32)//2
    margin_y = (height % 32)//2
    clean_cube = np.zeros((32*n_x, 32*n_y, depth))
    noisy_cube = np.zeros((32*n_x, 32*n_y, depth))
    scaling_cube = np.expand_dims(np.nansum(cube, axis=2), axis = 2) * 0.02 
    for x in tqdm(range(margin_x, width-32+1, 32)):
        for y in range(margin_y, height-32+1, 32):
            clean_patch = cube[x:x+32, y:y+32, :]
            scaling_patch = scaling_cube[x:x+32, y:y+32, :]
            pair = DataPair(clean_patch, transformation = False, inference = True)
            clean, noisy = pair.get_pair()
            # Conversion en tenseur torch (C, D, H, W)
            clean_tensor = clean.unsqueeze(0).permute(0, 1, 4, 3, 2)
            noisy_tensor = noisy.unsqueeze(0).permute(0, 1, 4, 3, 2)
            predicted_patch, predicted_map = infere(model, noisy_tensor, device)
            predicted_patch = predicted_patch.squeeze().squeeze().cpu().permute(2, 1, 0).numpy()
            noisy_cube[x-margin_x:x-margin_x+32, y-margin_y:y-margin_y+32, :] = noisy
            clean_cube[x-margin_x:x-margin_x+32, y-margin_y:y-margin_y+32, :] = predicted_patch
    clean_map = np.nansum(clean_cube, 2)
    return clean_cube, clean_map, noisy_cube

def reconstruct_cube_mean(model, cube, device, n_pixels=8): #ajouter un save_dir pour sauvegarder le cube (et la carte ?)
    #ajouter pour l'adaptation des canaux mettre des zéros si plus de 384 canaux, éventuellement changer le nombre de canaux.
    width, height, depth = cube.shape
    n_x = width // n_pixels
    n_y = height // n_pixels
    max_overlap = n_x*n_y
    clean_cube = torch.zeros((width, height, depth), device=device)
    counter = torch.zeros((width, height, depth))
    #TODO : pour gagner du temps on peut faire noisy_cube tous les 8 seulement (voir tous les 16)
    for x in tqdm(range(0, width-32+1, n_pixels)):
        for y in range(0, height-32+1, n_pixels):
            clean_patch = cube[x:x+32, y:y+32, :]
            pair = DataPair(clean_patch, transformation = False, inference = True)
            clean, noisy, p01, p99 = pair.get_pair()
            # Conversion en tenseur torch (C, D, H, W)
            clean_tensor = clean.unsqueeze(0).permute(0, 1, 4, 3, 2)
            noisy_tensor = noisy.unsqueeze(0).permute(0, 1, 4, 3, 2)

            clean_tensor = clean_tensor.squeeze().squeeze().permute(2, 1, 0)

            #Denormalize
            clean_tensor = clean_tensor.to(device)
            clean_tensor = denormalize(clean_tensor, p01, p99)
            
            clean_cube[x:x+32, y:y+32, :] += clean_tensor
            counter[x:x+32, y:y+32, :] +=1
    clean_cube = clean_cube/torch.maximum(counter,torch.ones_like(counter)).to(device) #avoid division by 0
    clean_map = torch.nansum(clean_cube, 2)
    return clean_cube, clean_map, noisy_cube

def reconstruct_cube_mean(model, cube, device, n_pixels=8): #ajouter un save_dir pour sauvegarder le cube (et la carte ?)
    #ajouter pour l'adaptation des canaux mettre des zéros si plus de 384 canaux, éventuellement changer le nombre de canaux.
    width, height, depth = cube.shape
    n_x = width // n_pixels
    n_y = height // n_pixels
    max_overlap = n_x*n_y
    clean_cube = torch.zeros((width, height, depth), device=device)
    noisy_cube = torch.zeros((width, height, depth), device=device)
    counter = torch.zeros((width, height, depth))
    #TODO : pour gagner du temps on peut faire noisy_cube tous les 8 seulement (voir tous les 16)
    for x in tqdm(range(0, width-32+1, n_pixels)):
        for y in range(0, height-32+1, n_pixels):
            clean_patch = cube[x:x+32, y:y+32, :]
            pair = DataPair(clean_patch, transformation = False, inference = True)
            clean, noisy, p01, p99 = pair.get_pair()
            # Conversion en tenseur torch (C, D, H, W)
            clean_tensor = clean.unsqueeze(0).permute(0, 1, 4, 3, 2)
            noisy_tensor = noisy.unsqueeze(0).permute(0, 1, 4, 3, 2)
            predicted_patch, predicted_map = infere(model, noisy_tensor, device)
            predicted_patch = predicted_patch.squeeze().squeeze().permute(2, 1, 0)
            noisy_tensor = noisy_tensor.squeeze().squeeze().permute(2, 1, 0)

            #Denormalize
            noisy_tensor = noisy_tensor.to(device)
            noisy_tensor = denormalize(noisy_tensor, p01, p99)
            predicted_patch = denormalize(predicted_patch, p01, p99)
            
            noisy_cube[x:x+32, y:y+32, :] += noisy_tensor
            clean_cube[x:x+32, y:y+32, :] += predicted_patch
            counter[x:x+32, y:y+32, :] +=1
    clean_cube = clean_cube/torch.maximum(counter,torch.ones_like(counter)).to(device) #avoid division by 0
    noisy_cube = noisy_cube/torch.maximum(counter,torch.ones_like(counter)).to(device)
    clean_map = torch.nansum(clean_cube, 2)
    return clean_cube, clean_map, noisy_cube



