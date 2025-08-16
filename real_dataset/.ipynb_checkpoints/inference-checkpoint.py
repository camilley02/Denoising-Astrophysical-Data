# Inference on the test set

import random
import torch
#import math
from metrics import mse, pnsr, ssim, accuracy_voxel
from utils import plot_volume_tensor
import os 

def test_inference(model, testloader, device, save_dir =None):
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
            outputs = model(inputs)

            # plot one example
            if i == batch_idx:
                inputs_plot = inputs.cpu()
                targets_plot = targets.cpu()
                outputs_plot = outputs.cpu()
                if save_dir is not None:
                    os.makedirs(save_dir, exist_ok=True)
                    plot_volume_tensor(inputs_plot[0], threshold=0.2, title="Entrée bruitée",
                                      savepath=os.path.join(save_dir, "input_noisy.png"))
                    plot_volume_tensor(outputs_plot[0], threshold=0.2, title="Sortie prédite",
                                      savepath=os.path.join(save_dir, "output_denoised.png"))
                    plot_volume_tensor(targets_plot[0], threshold=0.2, title="Volume propre",
                                      savepath=os.path.join(save_dir, "target_clean.png"))
                else:
                    plot_volume_tensor(inputs_plot[0], threshold=0.2, title="Entrée bruitée")
                    plot_volume_tensor(outputs_plot[0], threshold=0.2, title="Sortie prédite")
                    plot_volume_tensor(targets_plot[0], threshold=0.2, title="Volume propre")
                break
            

            # Calculate MSE for each batch
            mse_value = mse(outputs, targets)
            total_mse += mse_value

            # Calculate SSIM for each batch
            ssim_value = ssim(outputs, targets, data_range=1.0)
            total_ssim += ssim_value

            # Calculate voxel-wise accuracy
            accuracy_value = accuracy_voxel(outputs, targets, threshold=threshold)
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


