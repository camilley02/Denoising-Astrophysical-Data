import torch.nn as nn
import torch.nn.functional as F

class AutoEncoder3D(nn.Module):
    """
    3D convolutional autoencoder model.
    It consists of an encoder that compresses the input data into a lower-dimensional representation,
    and a decoder that reconstructs the original data from this representation.
    The model is designed to work with 3D data, such as volumetric images.

    Parameters:
        depth (int): The number of output channels for the first convolutional layer in the encoder which is for our case the depth of the images.
    """
    def __init__(self, depth):
        super(AutoEncoder3D, self).__init__()

        # Encoder
        self.enc1 = nn.Conv3d(1, depth, kernel_size=3, padding=1)
        #self.bn1 = nn.BatchNorm3d(depth) # Batch normalization do not improve the performance of the model on our synthetic dataset
        
        self.enc2 = nn.Conv3d(depth, 2*depth, kernel_size=3, padding=1)
        #self.bn2 = nn.BatchNorm3d(2*depth)

        self.pool = nn.MaxPool3d(2)

        # Decoder
        self.dec1 = nn.ConvTranspose3d(2*depth, depth, kernel_size=2, stride=2)
        #self.bn3 = nn.BatchNorm3d(depth)
        
        self.dec2 = nn.ConvTranspose3d(depth, 1, kernel_size=2, stride=2)

    def forward(self, x):
        # Encoder                    # Example of dimensions changements with this input shape : (1, 16, 32, 32) 
        x = F.relu(self.enc1(x))   # (16, 384, 32, 32)
        x = self.pool(x)             # (16, 192, 16, 16)
        x = F.relu(self.enc2(x))     # (32, 8, 16, 16)
        x = self.pool(x)             # (32, 4, 8, 8)

        # Decoder
        x = F.relu(self.dec1(x))    # (16, 8, 16, 16)
        x = self.dec2(x) # (1, 16, 32, 32) 
        #x = torch.sigmoid(x)  # No need because we use MSELoss (even with BCEWithLogitsLoss and L1Loss, it is truly better to not use sigmoid here)

        return x