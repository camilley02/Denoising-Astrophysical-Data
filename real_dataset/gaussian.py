import numpy as np
import torch

class GaussianNoise:
    """
    Gaussian Noise generator that adjusts the noise level based on a scaling factor.
    """

    def __init__(self, scaling_factor: float):
        """
        Parameters
        ----------
        scaling_factor : float
            Factor to scale the variance of the Gaussian noise.
        """
        self.scaling_factor = scaling_factor

    def generate(self, clean: np.ndarray, deep_frame: np.ndarray) -> np.ndarray:
        """
        Generate Gaussian noise with the same shape as `clean`.

        Parameters
        ----------
        clean : np.ndarray
            Clean input with shape (C, W, H, D) or (W, H, D).
        deep_frame : np.ndarray
            2D noise scaling map with shape (W, H).

        Returns
        -------
        noise : np.ndarray
            Noise array with the same shape as `clean`.
        """

        if isinstance(clean, torch.Tensor):
            clean = clean.detach().cpu().numpy()
        if isinstance(deep_frame, torch.Tensor):
            deep_frame = deep_frame.detach().cpu().numpy()

        clean = np.asarray(clean)
        deep_frame = np.asarray(deep_frame)

        if clean.ndim == 4:  # (C, W, H, D)
            C, W, H, D = clean.shape
            deep_frame_exp = np.expand_dims(deep_frame, axis=(0, -1))   # (1, W, H, 1)
            deep_frame_exp = np.repeat(deep_frame_exp, D, axis=-1)      # (1, W, H, D)
            deep_frame_exp = np.repeat(deep_frame_exp, C, axis=0)       # (C, W, H, D)
    
        elif clean.ndim == 3:  # (W, H, D)
            W, H, D = clean.shape
            deep_frame_exp = np.expand_dims(deep_frame, axis=-1)        # (W, H, 1)
            deep_frame_exp = np.repeat(deep_frame_exp, D, axis=-1)      # (W, H, D)
    
        else:
            raise ValueError(f"Expected clean to have 3 or 4 dims, got {clean.shape}")

        # Generate Gaussian noise
        noise = np.random.standard_normal(size=clean.shape) * np.sqrt(deep_frame_exp * self.scaling_factor)

        return noise.astype(clean.dtype)


