from synthetic_dataset.gaussian import GaussianKernel, GaussianNoise
from real_dataset.augmentations import augmentation_3d

import torch
import numpy as np

class DataPair:
    """
    Represent a pair with one clean data and one noisy data for a synthetic filament.

    Parameters:
    ----------
        data (3D numpy array): one data from datas_coordinates
        noise_mu (float): Mean of the gaussian noise added to the clean volume.
        noise_sigma (float): Standard deviation of the gaussian noise added to the clean volume.

    """
    def __init__(
        self,
        scaling_patch,
        clean_patch,
        transformation,
        noise_mu: float = 0.0,
        noise_sigma: float = 0.1,
        seed: int = None
    ):
        # Initialize the transformation function for data augmentation and the device
        self.transform = transformation
        
        # Create the filament
        self.clean_volume = clean_patch

        # Normalization of the patch
        print("Before normalisation : ", self.clean_volume[10,:, 100])
        p01 = np.nanpercentile(self.clean_volume, 1)
        p99 = np.nanpercentile(self.clean_volume, 99.99)
        print("p01 :", p01)
        print("p99 :", p99)
        a = p99-p01
        print("p99-p01 :",a)
        self.clean_volume = (self.clean_volume - p01) / (p99 - p01) # We normalize the cube
        self.clean_volume = np.nan_to_num(self.clean_volume, copy=True, nan=0.0, posinf=None, neginf=None)
        print("After normalisation : ", self.clean_volume[10,:, 100])

        # Transform to torch tensor with the channel dimension 
        self.clean_volume = torch.from_numpy(self.clean_volume).float().unsqueeze(0)
        
        # We apply random transformation
        if self.transform is not None and transformation :
            self.clean_volume = self.transform(self.clean_volume)
        
        # Add noise to the initial filament
        gaussian_noise = GaussianNoise(mu=noise_mu, sigma=noise_sigma) #Ajouter le seed en argument lors de l'inférence pour la création d'un cube bruité uniformément
                                                                        # Pas utile d'utiliser ça, on peut direct ajouter un bruit gaussien de la même dimension que le cube
        width, height, depth = clean_patch.shape        
        noise = gaussian_noise.generate(width, height, depth, scaling_patch)
        noise = torch.from_numpy(noise).float().unsqueeze(0)
        #noise = gaussian_noise.generate(width, height, depth)
        self.noisy_volume = self.clean_volume + noise

    def get_pair(self):
        """
        Return a tuple (clean volume, noisy volume).
        """
        return self.clean_volume, self.noisy_volume


class CubeDataset(torch.utils.data.Dataset):
    """
    Dataset pour un cube 3D numpy déjà chargé/prétraité.
    Découpe le cube en sous-cubes (patches) pour l'entraînement.
    """
    def __init__(self, cube, patch_size=32, coords=None, noise_mu=0.0, noise_sigma=0.1, base_seed = None, transformation = None):
        self.cube = cube
        self.patch_size = patch_size
        self.noise_mu = noise_mu
        self.noise_sigma = noise_sigma
        self.base_seed = base_seed
        if coords is not None:
            self.coords = coords
            self.n_samples = len(coords)
        else :
            self.n_samples = 100
            self.coords = self._generate_random_coords()
        if transformation is not None and transformation !=False :
            self.transform = augmentation_3d()
        self.scaling_cube = np.expand_dims(np.sum(cube, axis=2), axis = 2)

    def _generate_random_coords(self):
        w, h, d = self.cube.shape
        coords = []

        # We apply a mask to train only in 3/4 of the cube
        
        for _ in range(self.n_samples):
            while True:
                x = np.random.randint(0, w - self.patch_size)
                y = np.random.randint(0, h - self.patch_size)
                # Si la coordonnée n'est pas dans le 2e cadrant, on l'accepte
                if not (x > w // 2 and y < h // 2):
                    coords.append((x, y))
                    break
        return coords

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x, y = self.coords[idx]
        clean_patch = self.cube[x:x+self.patch_size, y:y+self.patch_size, :]
        scaling_patch = self.scaling_cube[x:x+self.patch_size, y:y+self.patch_size, :]
        pair = DataPair(scaling_patch * np.random.uniform(0.005, 0.02), clean_patch, self.transform, self.noise_mu, self.noise_sigma)
        clean_tensor, noisy_tensor = pair.get_pair()
            
        # Conversion in (C, D, H, W)
        clean_tensor = clean_tensor.permute(0, 3, 2, 1)
        noisy_tensor = noisy_tensor.permute(0, 3, 2, 1)
        return noisy_tensor, clean_tensor

def generate_all_coords(cube_shape, patch_size, n_samples, seed=None):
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
    coords = generate_all_coords(cube.shape, patch_size=32, n_samples=1000, seed=None)
    dataset = CubeDataset(cube, patch_size=32, coords=coords, noise_sigma=0.1)
    print(f"Nombre d'exemples dans le dataset : {len(dataset)}")
    noisy, clean = dataset[0]
    print("Forme du patch propre  :", clean.shape)
    print("Forme du patch bruité :", noisy.shape)