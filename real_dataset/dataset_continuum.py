from real_dataset.gaussian import GaussianNoise
from real_dataset.augmentations import augmentation_continuum
from preprocessing.continuum_removal_and_denoising.continuum_removal import remove_continuum

import random
import torch
import numpy as np
from tqdm import tqdm

class CubeDataset(torch.utils.data.Dataset):
    """
    Dataset of pair with one clean data with its continuum removed and one noisy data (patch wise normalization)

    Parameters:
    ----------
        cube (numpy.ndarray): The 3D cube data.
        n_samples (int): Number of samples to generate.
        deep_frame (numpy.ndarray): Deep frame data for noise generation.
        patch_size (int): Size of the patches to extract.
        coords (str): If 'train_coords', use specific coordinates for training; otherwise, generate
            random coordinates.
        base_seed (int): Base seed for random number generation.
        transformation (bool): If True, apply transformations to the data.
    """
    def __init__(self, cube, n_samples, deep_frame, patch_size=32, coords=None, base_seed=None, transformation=None):
        self.cube = cube
        self.patch_size = patch_size
        self.base_seed = base_seed
        self.transform = augmentation_continuum() if transformation else None
        self.n_samples = n_samples
        self.deep_frame = deep_frame

        if coords=='train_coords':
            self.coords = self.generate_train_coords()
        else:
            self.coords = self.generate_random_coords()

        # Pre computing of patches with and without continuum
        self.precomputed_patches = []
        for x, y in tqdm(self.coords, desc="Pre computing patches"):
            clean_patch = cube[x:x+patch_size, y:y+patch_size, :]
            deep_patch = self.deep_frame[x:x+patch_size, y:y+patch_size]
            
            # Normalization
            p01 = np.percentile(clean_patch, 1)
            p99 = np.percentile(clean_patch, 99.99)
            denom = max(p99 - p01, 1e-22)
            clean_patch_norm = (clean_patch - p01) / denom
            deep_patch_norm = (deep_patch - p01) / denom
            assert np.isfinite(clean_patch_norm).all(), "clean_patch_norm contains NaN or Inf!"
            assert np.isfinite(deep_patch_norm).all(), "deep_patch_norm contains NaN or Inf!"

            # Removing continuum on normalized patch (clean)
            clean_patch_no_continuum = remove_continuum(clean_patch_norm)
            
            self.precomputed_patches.append({
                'clean_no_continuum': clean_patch_no_continuum.astype(np.float32),
                'clean_with_continuum': clean_patch_norm.astype(np.float32),
                'deep': deep_patch_norm.astype(np.float32),
                'p01': p01,
                'p99': p99
            })

    def __len__(self):
        """
        Return the number of patches.
        """
        return len(self.precomputed_patches)
    
    def generate_random_coords(self):
        """
        Generate random coordinates for extracting patches.
        """
        coords = []
        w, h, _ = self.cube.shape
    
        for _ in range(self.n_samples):
            x = np.random.randint(0, w - self.patch_size + 1)
            y = np.random.randint(0, h - self.patch_size + 1)
            coords.append((x, y))
        return coords
    
    def generate_train_coords(self):
        """
        Generate coordinates restricted to the bottom left 25% of the image for training.
        """
        coords = []
        w, h, _ = self.cube.shape

        # Restrict to the bottom left 25% of the image
        max_x = w // 2 - self.patch_size
        max_y = h // 2 - self.patch_size

        for _ in range(self.n_samples):
            x = np.random.randint(0, max_x + 1)
            y = np.random.randint(0, max_y + 1)
            coords.append((x, y))
        return coords

    def __getitem__(self, idx):
        """
        Retrieve a pair of data from the dataset after creating the noisy one and remove the continuum
        from the clean and apply the set of transformations for generalization.
        Args:
        ----
            idx (int): Index of the pair to retrieve.
        """
        patch_data = self.precomputed_patches[idx]

        # Clean without continuum
        clean_volume_no_cont = patch_data['clean_no_continuum']
        clean_tensor = torch.from_numpy(clean_volume_no_cont).unsqueeze(0)

        # Patch with continuum to generate the noisy
        clean_volume_with_cont = patch_data['clean_with_continuum']
        clean_tensor_for_noisy = torch.from_numpy(clean_volume_with_cont).unsqueeze(0)

        deep_patch = patch_data['deep'] 
        
        # Before augmentation
        sample = {
            "image": clean_tensor_for_noisy,
            "label": clean_tensor
        }

        # Apply the same random augmentations to the clean with and without continuum
        if self.transform is not None:
            sample = self.transform(sample)
            clean_tensor_for_noisy = sample["image"]
            clean_tensor = sample["label"]

        # Adding noise to patch with continuum
        scaling_values = random.uniform(1, 10)
        gaussian_noise = GaussianNoise(scaling_factor=scaling_values)
        clean_np = clean_tensor_for_noisy.numpy() if isinstance(clean_tensor_for_noisy, torch.Tensor) else clean_tensor_for_noisy
        noise = gaussian_noise.generate(clean_np, deep_patch)
        noise = torch.from_numpy(noise).float()
        noisy_tensor = clean_tensor_for_noisy + noise

        # Permute to correspond to (C, D, H, W)
        clean_tensor = clean_tensor.permute(0, 3, 2, 1)
        noisy_tensor = noisy_tensor.permute(0, 3, 2, 1)

        return noisy_tensor, clean_tensor