from synthetic_dataset.gaussian import GaussianKernel, GaussianNoise

import torch
import numpy as np

class UnsupervisedData:
    """
    Represent a data which is the clean_patch noised.

    Parameters:
    ----------
        data (3D numpy array): one data from datas_coordinates
        noise_mu (float): Mean of the gaussian noise added to the clean patch.
        noise_sigma (float): Standard deviation of the gaussian noise added to the clean patch.

    """
    def __init__(
        self,
        clean_patch,
        noise_mu: float = 0.0,
        noise_sigma: float = 0.1,
        seed: int = 42, 
    ):

        self.clean_volume = clean_patch
        
        # Add noise to the initial filament
        gaussian_noise = GaussianNoise(mu=noise_mu, sigma=noise_sigma, seed=seed)
        width, height, depth = self.clean_volume.shape
        noise = gaussian_noise.generate(width, height, depth)
        self.noisy_volume = self.clean_volume + noise

    def get_data(self):
        """
        Return a noisy volume.
        """
        return self.noisy_volume


class UnsupervisedCubeDataset(torch.utils.data.Dataset):
    """
    Dataset pour un cube 3D numpy déjà chargé/prétraité.
    Découpe le cube en sous-cubes (patches) pour l'entraînement.
    """
    def __init__(self, cube, patch_size=32, coords=None, noise_mu=0.0, noise_sigma=0.1, base_seed = 42):
        self.cube = cube
        self.patch_size = patch_size
        self.noise_mu = noise_mu
        self.noise_sigma = noise_sigma
        self.base_seed = base_seed
        if coords is not None:
                    self.coords = coords
                    self.n_samples = len(coords)
        else:
            self.n_samples = 100
            self.coords = self._generate_random_coords()

    def _generate_random_coords(self):
        w, h, d = self.cube.shape
        coords = []
        for _ in range(self.n_samples):
            x = np.random.randint(0, w - self.patch_size)
            y = np.random.randint(0, h - self.patch_size)
            coords.append((x, y))
        return coords

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x, y = self.coords[idx]
        clean_patch = self.cube[x:x+self.patch_size, y:y+self.patch_size, :]
        data = UnsupervisedData(clean_patch, self.noise_mu, self.noise_sigma)
        noisy = data.get_data()
        # Conversion en tenseur torch (C, D, H, W)
        noisy_tensor = torch.from_numpy(noisy).float().unsqueeze(0)
        return noisy_tensor


def generate_all_coords(cube_shape, patch_size, n_samples, seed=42):
    w, h, d = cube_shape
    rng = np.random.default_rng(seed)
    coords = []
    for _ in range(n_samples):
        x = rng.integers(0, w - patch_size)
        y = rng.integers(0, h - patch_size)
        coords.append((x, y))
    return coords

# Example of how to use the dataset
if __name__ == "__main__":
    # Load a preprocessed cube
    cube = np.load('data/cube_cleared.npy') # preprocessed cube

    # Création du dataset
    coords = generate_all_coords(cube.shape, patch_size=32, n_samples=1000, seed=42)
    dataset = UnsupervisedCubeDataset(cube, patch_size=32, coords=coords, noise_sigma=0.1)
    print(f"Nombre d'exemples dans le dataset : {len(dataset)}")
    noisy = dataset[0]
    print("Forme du patch propre  :", clean.shape)
    print("Forme du patch bruité :", noisy.shape)