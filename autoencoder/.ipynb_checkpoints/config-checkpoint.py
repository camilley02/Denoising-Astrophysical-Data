# Dictionary that contains all the necessary parameters for training our AutoEncoder model.

import torch
import torch.nn as nn
import torch.optim as optim

# Note : if the configuration becomes too complex or nested, it is better to use a config class or a config file (like a .json or .yaml) and load it with a library like `json` or `yaml`.

config_autoencoder = {
    # Model
    'model_type': 'AutoEncoder3D',

    # Dataset
    'batch_size': 4,
    'num_workers': 4, # Number of workers for DataLoader (number of threads for loading data -> maybe increase it if a lot of CPU cores available)
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',

    # Training
    'nb_epochs': 5,
    'lr': 1e-4, # Learning rate
    'optimizer': optim.Adam,
    'loss': nn.MSELoss(),
}