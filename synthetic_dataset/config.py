# Dictionnary containing configuration parameters for the synthetic dataset generation.

import torch

config_dataset = {
    # General
    'seed': None,

    # Dataset
    'n_samples': 1000,
    'width': 32, # x axis
    'height': 32, # y axis
    'depth': 16, # z axis
    'deg': 7,
    'sigma_range': (0.01, 0.05),
    'split_ratio': 0.8,
}