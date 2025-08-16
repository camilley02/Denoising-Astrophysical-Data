import torch
from noise2self.mask import random_mask_3d

def noise2self_loss(predictions, targets, patch_size=2, phase_x=0, phase_y=0, phase_z=0):
    """
    MSE loss calculée uniquement sur un sous-ensemble structuré (masque grille 3D) des voxels.
    """
    # predictions/targets shape: (batch, channel, D, H, W)
    #D, H, W = predictions.shape[-3:]
    mask = random_mask_3d(predictions.shape[-3:], mask_ratio=0.75).to(predictions.device)
    #mask = pixel_grid_mask_3d((D, H, W), patch_size, phase_x, phase_y, phase_z).to(predictions.device)
    # Adapter le masque à la batch et aux canaux
    mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
    mask = mask.expand_as(predictions)     # (batch, channel, D, H, W)
    loss = ((predictions - targets) ** 2 * mask).sum() / mask.sum()
    return loss
    
