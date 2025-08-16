# Dictionnary containing configuration parameters for the synthetic dataset generation.

import torch

config_dataset = {
    # General
    'seed': None,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',

    # Dataset
    'patch_size': 32,
    'width': 32, # x axis
    'height': 32, # y axis
    'depth': 384, # z axis
    'n_samples': 300,
    'noise_mu': 0.0,
    'noise_sigma': 0.1,
}