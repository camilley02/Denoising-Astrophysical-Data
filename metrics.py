import torch
from pytorch_msssim import ssim as ssim_metric

def mse(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute the Mean Squared Error (MSE) between outputs and targets.
    Args:
    ----
        outputs (torch.Tensor): Predicted outputs.
        targets (torch.Tensor): Ground truth targets.
    Returns:
    -------
        torch.Tensor: MSE value.
    """
    return torch.mean((outputs - targets) ** 2)

def pnsr(mse_value, max_val=1.0, epsilon=1e-15):
    """
    Compute the Peak Signal-to-Noise Ratio (PSNR) from an MSE value.
    
    Args:
    ----
        mse_value (torch.Tensor or float): MSE value or tensor containing a single MSE.
        max_val (float): Maximum possible pixel (or voxel) value.
        epsilon (float): Small value to avoid division by zero.
        
    Returns:
    -------
        float: PSNR value in dB.
    """
    # Convert to torch tensor if a float is passed
    if isinstance(mse_value, float):
        mse_value = torch.tensor(mse_value)
    
    mse_value = mse_value + epsilon
    psnr_value = 20 * torch.log10(max_val / torch.sqrt(mse_value))
    
    return psnr_value


def ssim(output: torch.Tensor, target: torch.Tensor, data_range=1.0) -> torch.Tensor:
    """
    Compute the Structural Similarity Index (SSIM) between output and target, the mean SSIM over the batch.
    Args:
    ----
        output (torch.Tensor): Predicted outputs.
        target (torch.Tensor): Ground truth targets.
        data_range (float): The dynamic range of the data, typically 1.0 for normalized data.
    Returns:
    -------
        torch.Tensor: Mean SSIM value over the batch.
    """
    ssim_values = ssim_metric(output, target, data_range=data_range, size_average=False)
    return ssim_values.mean()

def accuracy_voxel(outputs: torch.Tensor, targets: torch.Tensor, threshold=0.01) -> torch.Tensor:
    """
    Compute the voxel-wise accuracy between outputs and targets.
    Args:
    ----
        outputs (torch.Tensor): Predicted outputs.
        targets (torch.Tensor): Ground truth targets.
        threshold (float): Threshold to determine if a voxel is similar to another.
    Returns:
    -------
        torch.Tensor: Accuracy value.
    """
    preds = outputs > threshold
    targets_bin = targets > threshold
    correct = (preds == targets_bin).float().mean()
    return correct