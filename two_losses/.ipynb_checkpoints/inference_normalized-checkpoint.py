import torch
import numpy as np
from real_dataset_2_losses.dataset import DataPair
from tqdm import tqdm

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

def reconstruct_normalized_cube_mean(model, cube, device, n_pixels=8): #ajouter un save_dir pour sauvegarder le cube (et la carte ?)
    #ajouter pour l'adaptation des canaux mettre des zéros si plus de 384 canaux, éventuellement changer le nombre de canaux.
    width, height, depth = cube.shape
    n_x = width // n_pixels
    n_y = height // n_pixels
    max_overlap = n_x*n_y
    clean_cube = torch.zeros((width, height, depth), device=device)
    noisy_cube = torch.zeros((width, height, depth), device=device)
    counter = torch.zeros((width, height, depth))
    scaling_cube = np.expand_dims(np.nansum(cube, axis=2), axis = 2)
    #TODO : pour gagner du temps on peut faire noisy_cube tous les 8 seulement (voir tous les 16)
    for x in tqdm(range(0, width-32+1, n_pixels)):
        for y in range(0, height-32+1, n_pixels):
            clean_patch = cube[x:x+32, y:y+32, :]
            scaling_patch = scaling_cube[x:x+32, y:y+32, :]
            pair = DataPair(scaling_patch, clean_patch, transformation = False, inference = True)
            clean, noisy = pair.get_pair()
            # Conversion en tenseur torch (C, D, H, W)
            clean_tensor = clean.unsqueeze(0).permute(0, 1, 4, 3, 2)
            noisy_tensor = noisy.unsqueeze(0).permute(0, 1, 4, 3, 2)
            predicted_patch, predicted_map = infere(model, noisy_tensor, device)
            predicted_patch = predicted_patch.squeeze().squeeze().permute(2, 1, 0)
            noisy_tensor = noisy_tensor.squeeze().squeeze().permute(2, 1, 0)            
            noisy_cube[x:x+32, y:y+32, :] += noisy_tensor.to(device)
            clean_cube[x:x+32, y:y+32, :] += predicted_patch
            counter[x:x+32, y:y+32, :] +=1
    clean_cube = clean_cube/torch.maximum(counter,torch.ones_like(counter)).to(device) #avoid division by 0
    noisy_cube = noisy_cube/torch.maximum(counter,torch.ones_like(counter)).to(device)
    clean_map = torch.nansum(clean_cube, 2)
    return clean_cube, clean_map, noisy_cube

def test_reconstruct_cube_mean(model, cube, device, n_pixels=8): #ajouter un save_dir pour sauvegarder le cube (et la carte ?)
    #ajouter pour l'adaptation des canaux mettre des zéros si plus de 384 canaux, éventuellement changer le nombre de canaux.
    width, height, depth = cube.shape
    n_x = width // n_pixels
    n_y = height // n_pixels
    max_overlap = n_x*n_y
    clean_cube = torch.zeros((width, height, depth), device=device)
    counter = torch.zeros((width, height, depth), device=device)
    #TODO : pour gagner du temps on peut faire noisy_cube tous les 8 seulement (voir tous les 16)
    for x in tqdm(range(0, width-32+1, n_pixels)):
        for y in range(0, height-32+1, n_pixels):
            clean_patch = cube[x:x+32, y:y+32, :]
            clean_cube[x:x+32, y:y+32, :] += torch.from_numpy(clean_patch).to(device)
            counter[x:x+32, y:y+32, :] +=1
    clean_cube = clean_cube/torch.maximum(counter,torch.ones_like(counter)).to(device) #avoid division by 0
    clean_map = torch.nansum(clean_cube, 2)
    return clean_cube, clean_map

    
def test_reconstruct_cube_mean2(model, cube, device, n_pixels=8): #ajouter un save_dir pour sauvegarder le cube (et la carte ?)
    #ajouter pour l'adaptation des canaux mettre des zéros si plus de 384 canaux, éventuellement changer le nombre de canaux.
    width, height, depth = cube.shape
    n_x = width // n_pixels
    n_y = height // n_pixels
    max_overlap = n_x*n_y
    clean_cube = torch.zeros((width, height, depth), device=device)
    counter = torch.zeros((width, height, depth))
    scaling_cube = np.expand_dims(np.nansum(cube, axis=2), axis = 2) * 0.02 #0.02 paramètre fixe à l'inférence, mais modifié à chaque patch lors de l'entraînement 
    #TODO : pour gagner du temps on peut faire noisy_cube tous les 8 seulement (voir tous les 16)
    for x in tqdm(range(0, width-32+1, n_pixels)):
        for y in range(0, height-32+1, n_pixels):
            clean_patch = cube[x:x+32, y:y+32, :]
            scaling_patch = scaling_cube[x:x+32, y:y+32, :]
            pair = DataPair(scaling_patch, clean_patch, transformation = False, inference = True)
            clean, noisy = pair.get_pair()
            # Conversion en tenseur torch (C, D, H, W)
            clean_tensor = clean.unsqueeze(0).permute(0, 1, 4, 3, 2)
            predicted_patch, predicted_map = infere(model, clean_tensor, device)
            predicted_patch = predicted_patch.squeeze().squeeze().permute(2, 1, 0)
            clean_cube[x:x+32, y:y+32, :] += predicted_patch
            counter[x:x+32, y:y+32, :] +=1
    clean_cube = clean_cube/torch.maximum(counter,torch.ones_like(counter)).to(device) #avoid division by 0
    clean_map = torch.nansum(clean_cube, 2)
    return clean_cube, clean_map