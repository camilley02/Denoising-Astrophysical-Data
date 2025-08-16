# Inference on the test set for denoising & continuum removing and patch-wise normalization for the dataset

import random
import torch
import numpy as np
from metrics import mse, pnsr, ssim, accuracy_voxel
from utils import plot_volume_tensor, plot_map, normalize_map, denormalize
import os
from tqdm import tqdm
from preprocessing.continuum_removal_and_denoising.preprocessing import remove_continuum
from real_dataset.gaussian import GaussianNoise

def test_inference(model, testloader, device, save_dir=None):
    """
    Perform inference on the test set and evaluate the model using MSE, PSNR, SSIM, and voxel-wise accuracy.
    Plot one example from the test set.

    Args:
        model (nn.Module): The trained model to evaluate.
        testloader (DataLoader): DataLoader for the test set.
        device (torch.device): Device to perform inference on (CPU or GPU).
        save_dir (str or None): Directory to save plots. If None, plots are displayed.
    """
    model.eval()  # Disable dropout and batchnorm
    with torch.no_grad():
        # Pick a random batch to plot
        batch_idx_to_plot = random.randint(0, len(testloader)-1)

        total_mse = 0.0
        total_ssim = 0.0
        total_accuracy = 0.0
        nb_batches = 0
        threshold = 0.01

        for i, (inputs, targets) in enumerate(testloader):
            nb_batches += 1
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs_cube, outputs_map = model(inputs)

            # Plot one example
            if i == batch_idx_to_plot:
                inputs_plot = inputs.cpu()
                targets_plot = targets.cpu()
                outputs_cube_plot = outputs_cube.cpu()
                outputs_map_plot = outputs_map.cpu()

                # Map projections
                inputs_map = torch.sum(inputs_plot, 2)
                targets_map = torch.sum(targets_plot, 2)
                outputs_map_plot = torch.sum(outputs_map_plot, 2)  

                # Normalize maps for plotting
                inputs_map = normalize_map(inputs_map)
                targets_map = normalize_map(targets_map)
                outputs_map_plot = normalize_map(outputs_map_plot)

                # Create directory if needed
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
                    plot_map(outputs_map_plot[0], title="Sortie prédite",
                             savepath=os.path.join(save_dir, "output_map_denoised.png"))
                    plot_map(targets_map[0], title="Carte propre",
                             savepath=os.path.join(save_dir, "target_map_clean.png"))
                else:
                    plot_volume_tensor(inputs_plot[0], threshold=0.2, title="Entrée bruitée")
                    plot_volume_tensor(outputs_cube_plot[0], threshold=0.2, title="Sortie prédite")
                    plot_volume_tensor(targets_plot[0], threshold=0.2, title="Volume propre")
                    plot_map(inputs_map[0], title="Carte d'entrée bruitée")
                    plot_map(outputs_map_plot[0], title="Sortie prédite")
                    plot_map(targets_map[0], title="Carte propre")

            # Calculate MSE for each batch
            mse_value = mse(outputs_cube, targets)
            total_mse += mse_value.item()

            # Calculate SSIM for each batch
            ssim_value = ssim(outputs_cube, targets, data_range=1.0)
            total_ssim += ssim_value.item()

            # Calculate voxel-wise accuracy
            accuracy_value = accuracy_voxel(outputs_cube, targets, threshold=threshold)
            total_accuracy += accuracy_value.item()

        # Metrics averaged over all batches
        mean_mse = total_mse / nb_batches
        mean_psnr = pnsr(mean_mse, max_val=1.0)
        mean_ssim = total_ssim / nb_batches
        mean_accuracy = total_accuracy / nb_batches

        print(f"Mean MSE on the test set: {mean_mse:.4f}")
        print(f"Mean PSNR on the test set: {mean_psnr:.4f} dB")
        print(f"Mean SSIM on the test set: {mean_ssim:.4f}")
        print(f"Mean voxel-wise accuracy (threshold={threshold}): {mean_accuracy:.4f}")


def infere(model, inputs, device):
    """
    Perform inference on the test set and evaluate the model using MSE, PNSR, SSIM, and voxel-wise accuracy. Plot one example from the test set.
    Args:
    ----
        model (nn.Module): The trained model to evaluate.
        testloader (DataLoader): DataLoader for the test set.
        device (torch.device): Device to perform inference on (CPU or GPU).
    """
    model.eval()
    with torch.no_grad():
        inputs = inputs.to(device)
        outputs_cube, outputs_map = model(inputs)
    return outputs_cube, outputs_map
            

def reconstruct_cube(model, cube, device, deep_frame, n_pixels=8):
    """
    Reconstruct a cube from the model by inferring on noised patches of the original cube (test the model).
    Args:
    ----
        model (nn.Module): The trained model to evaluate.
        cube (np.ndarray): The input cube to reconstruct.
        device (torch.device): Device to perform inference on (CPU or GPU).
        deep_frame (np.ndarray): Deep frame data for noise generation. 
        n_pixels (int): Step size for patch extraction (increase n_pixels to speed up reconstruction and decrease n_pixels for better quality).
    Returns:
    -------
        clean_cube (torch.Tensor): Reconstructed clean cube.
        clean_map (torch.Tensor): Map of the reconstructed clean cube.
        noisy_cube (torch.Tensor): Noisy cube reconstructed from the model.
    """
    # TODO : adapt for channel adjustment (add zeros if more than 384 channels, possibly change the number of channels)
    width, height, depth = cube.shape
    clean_cube = torch.zeros((width, height, depth), device=device, dtype=torch.float64)
    noisy_cube = torch.zeros((width, height, depth), device=device, dtype=torch.float64)
    counter = torch.zeros((width, height, depth), device=device)
    for x in tqdm(range(0, width-32+1, n_pixels)):
        for y in range(0, height-32+1, n_pixels):
            clean_patch = cube[x:x+32, y:y+32, :]
            deep_patch = deep_frame[x:x+32, y:y+32]

            # Normalization 
            p01 = np.percentile(clean_patch, 1)
            p99 = np.percentile(clean_patch, 99.99)
            denom = max(p99 - p01, 1e-22)
            clean = (clean_patch - p01) / denom
            deep_patch_norm = (deep_patch - p01) / denom
            assert np.isfinite(clean).all()

            # Add noise to the initial filament
            scaling_values = 5
            gaussian_noise = GaussianNoise(scaling_factor=scaling_values)
            
            # Convert clean tensor to NumPy if needed
            #clean_np = clean.numpy() if isinstance(clean, torch.Tensor) else clean
            
            # Generate noise
            noise = gaussian_noise.generate(clean, deep_patch_norm)
            
            # Convert back to torch and add noise
            noisy = clean + noise
            
            clean = remove_continuum(clean)

            noisy = torch.from_numpy(noisy).float()
            clean = torch.from_numpy(clean).float()


            # Convert in torch tensor (batch, C, D, H, W)
            clean_tensor = clean.unsqueeze(0).unsqueeze(0).permute(0, 1, 4, 3, 2)
            noisy_tensor = noisy.unsqueeze(0).unsqueeze(0).permute(0, 1, 4, 3, 2)
            predicted_patch, predicted_map = infere(model, noisy_tensor, device)
            predicted_patch = predicted_patch.squeeze().squeeze().permute(2, 1, 0)
            noisy_tensor = noisy_tensor.squeeze().squeeze().permute(2, 1, 0)

            #Denormalize
            noisy_tensor = noisy_tensor.to(device)
            noisy_tensor = denormalize(noisy_tensor, p01, p99)
            predicted_patch = denormalize(predicted_patch, p01, p99)

            assert np.isfinite(noisy_tensor.cpu().numpy()).all(), "noisy_tensor contains NaN or Inf!"

            assert np.isfinite(predicted_patch.cpu().numpy()).all(), "predicted_patch contains NaN or Inf!"
            
            noisy_cube[x:x+32, y:y+32, :] += noisy_tensor
            clean_cube[x:x+32, y:y+32, :] += predicted_patch
            counter[x:x+32, y:y+32, :] +=1
            
    clean_cube = clean_cube/torch.maximum(counter,torch.ones_like(counter)).to(device) #avoid division by 0
    noisy_cube = noisy_cube/torch.maximum(counter,torch.ones_like(counter)).to(device)
    clean_map = torch.sum(clean_cube, 2)
    return clean_cube, clean_map, noisy_cube


def reconstruct_cube_without_noise(model, cube, device, deep_frame, n_pixels=8):
    """
    Reconstruct a cube from the model by inferring on patches of the original cube (final task).
    Args:
    ----
        model (nn.Module): The trained model to evaluate.
        cube (np.ndarray): The input cube to reconstruct.
        device (torch.device): Device to perform inference on (CPU or GPU).
        deep_frame (np.ndarray): Deep frame data for noise generation. 
        n_pixels (int): Step size for patch extraction (increase n_pixels to speed up reconstruction and decrease n_pixels for better quality).
    Returns:
    -------
        clean_cube (torch.Tensor): Reconstructed clean cube.
        clean_map (torch.Tensor): Map of the reconstructed clean cube.
        noisy_cube (torch.Tensor): Noisy cube reconstructed from the model.
    """
    # TODO : adapt for channel adjustment (add zeros if more than 384 channels, possibly change the number of channels)
    width, height, depth = cube.shape
    clean_cube = torch.zeros((width, height, depth), device=device, dtype=torch.float64)
    counter = torch.zeros((width, height, depth), device=device)
    for x in tqdm(range(0, width-32+1, n_pixels)):
        for y in range(0, height-32+1, n_pixels):
            clean_patch = cube[x:x+32, y:y+32, :]

            # Normalization 
            p01 = np.percentile(clean_patch, 1)
            p99 = np.percentile(clean_patch, 99.99)
            denom = max(p99 - p01, 1e-22)
            clean = (clean_patch - p01) / denom
            assert np.isfinite(clean).all()

            
            clean = torch.from_numpy(clean).float()

            # Convert in torch tensor (batch, C, D, H, W)
            clean_tensor = clean.unsqueeze(0).unsqueeze(0).permute(0, 1, 4, 3, 2)
            predicted_patch, predicted_map = infere(model, clean_tensor, device)
            predicted_patch = predicted_patch.squeeze().squeeze().permute(2, 1, 0)

            #Denormalize
            predicted_patch = denormalize(predicted_patch, p01, p99)

            assert np.isfinite(predicted_patch.cpu().numpy()).all(), "predicted_patch contains NaN or Inf!"
            
            clean_cube[x:x+32, y:y+32, :] += predicted_patch
            counter[x:x+32, y:y+32, :] +=1
            
    clean_cube = clean_cube/torch.maximum(counter,torch.ones_like(counter)).to(device) #avoid division by 0
    clean_map = torch.sum(clean_cube, 2)
    return clean_cube, clean_map


