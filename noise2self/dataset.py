from synthetic_dataset.gaussian import GaussianKernel, GaussianNoise
from synthetic_dataset.filament import Filament
from numpy.polynomial import Polynomial

import torch
import numpy as np

class UnsupervisedData:
    """
    Represent a data which is one noisy data for a synthetic filament.

    Parameters:
    ----------
        width (int): Width of the volume (x axis).
        height (int): Height of the volume (y axis).
        depth (int): Depth of the volume (z axis).
        coeffs_polynomial (list): Coefficients of the polynomial defining the filament shape.
            If None, default coefficients are used.
        kernel_size (int): Size of the gaussian kernel used to thicken the filament.
        noise_mu (float): Mean of the gaussian noise added to the clean volume.
        noise_sigma (float): Standard deviation of the gaussian noise added to the clean volume.

    """
    def __init__(
        self,
        width: int = 32, 
        height: int = 32, 
        depth: int = 16,
        coeffs_polynomial: list = None,
        kernel_size: int = 8,
        noise_mu: float = 0.0,
        noise_sigma: float = 0.01,
    ):
        # Default coefficients if not given
        if coeffs_polynomial is None:
            coeffs_polynomial = [
                0.3,  # a0
                0.9, -1.5, 2.1, -1.8, 0.9, -0.2, 0.2  # a1..a7
            ]

        # Create the filament
        self.fil = Filament(width, height, depth, coeffs_polynomial)
        self.fil.compute_coordinates()
        self.fil.coords_to_volume()

        # Create and plot the gaussian kernel
        gaussian_kernel = GaussianKernel(size=kernel_size)
        self.kernel = gaussian_kernel.generate()

        # Convolve the filament with the gaussian kernel to thicken the filament
        self.clean_volume, _ = self.fil.thicken(self.kernel)
        
        # Add noise to the initial filament
        gaussian_noise = GaussianNoise(mu=noise_mu, sigma=noise_sigma)
        noise = gaussian_noise.generate(width, height, depth)
        self.noisy_volume = self.clean_volume + noise

    def get_data(self):
        """
        Return a tuple (clean volume, noisy volume).
        """
        return self.noisy_volume


class UnsupervisedDataset:
    """
    Dataset of Data

    Parameters:
    ----------
        specs : List of specifications for each Data.
            Each specification is a dictionary that can contain:
                - width (int): Width of the volume (default: 32).
                - height (int): Height of the volume (default: 32).
                - depth (int): Depth of the volume (default: 16).
                - coeffs_polynomial (list): Coefficients of the polynomial defining the filament shape.
                - kernel_size (int): Size of the gaussian kernel used to thicken the filament (default: 8).
                - noise_mu (float): Mean of the gaussian noise added to the clean volume (default: 0.0).
                - noise_sigma (float): Standard deviation of the gaussian noise added to the clean volume (default: 0.1).

        Example:
            specs = [
                {'width':32,'height':32,'depth':16,'coeffs_polynomial':[...]} ,
                {...},
            ]
    """
    def __init__(
        self,
        specs: list,
    ):
        self.datas = [
            UnsupervisedData(
                width=s.get('width',32),
                height=s.get('height',32),
                depth=s.get('depth',16),
                coeffs_polynomial=s.get('coeffs_polynomial'),
                kernel_size=s.get('kernel_size',8),
                noise_mu=s.get('noise_mu',0.0),
                noise_sigma=s.get('noise_sigma',0.1)
            )
            for s in specs
        ]

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, idx):
        """
        Retrieve a data from the dataset.

        Arg :
        ----
        idx : Index of the data to retrieve.

        """
        noisy = self.datas[idx].get_data()
        # Converting in float32 tensor and adding a "canal" dimension
        noisy_tensor = torch.tensor(noisy, dtype=torch.float32).unsqueeze(0).permute(0, 3, 2, 1)  # (C, D, H, W)
        return noisy_tensor  # input



# Use example
if __name__ == "__main__":
    # Definition of 3 different specifications
    specs = [
        {'coeffs_polynomial':[0.3,0.9,-1.5,2.1,-1.8,0.9,-0.2,0.2]},
        {'coeffs_polynomial':[0.2,1.0,-1.0,1.5,-1.5,0.8,-0.1,0.1], 'noise_sigma':0.2},
        {'coeffs_polynomial':[0.4,0.8,-1.2,1.8,-1.7,0.7,-0.3,0.3], 'kernel_size':10}
    ]

    unsupervised_dataset = UnsupervisedDataset(specs)
    print(f"Nombre d'exemples dans le dataset : {len(unsupervised_dataset)}")
    noisy = unsupervised_dataset[0]
    print("Forme du volume bruité :", noisy.shape)