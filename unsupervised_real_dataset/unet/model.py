import torch
from torch import nn
import torch.nn.functional as F

class DownDoubleConv(nn.Module):
    """
    Double convolutional layer for downsampling in a U-Net architecture.
    This module applies two 3D convolutional layers with batch normalization and ReLU activation.
    Parameters:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
    The first convolution doubles the number of channels, and the second convolution outputs the specified number of channels.
    """
    def __init__(self, in_channels, out_channels):
        super(DownDoubleConv, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv3d(in_channels, 2*in_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(2*in_channels),
            nn.ReLU(),
            nn.Conv3d(2*in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
    def forward(self, x):
        return self.layer(x)
    
class UpDoubleConv(nn.Module):
    """
    Double convolutional layer for upsampling in a U-Net architecture.
    This module applies two 3D convolutional layers with batch normalization and ReLU activation.

    Parameters:
    ----------
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
    The first convolution keeps the number of channels, and the second convolution outputs the specified number of channels.
    """
    def __init__(self, in_channels, out_channels):
        super(UpDoubleConv, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
    def forward(self, x):
        return self.layer(x)

class Down_DC(nn.Module):
    """
    Downsampling block in a U-Net architecture.
    This module combines a max pooling layer with a double convolutional layer for downsampling.

    Parameters:
    ----------
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
    The max pooling layer reduces the spatial dimensions by a factor of 2, and the double convolutional layer processes the downsampled input.
    """
    def __init__(self, in_channels, out_channels):
        super(Down_DC, self).__init__()
        self.layer = nn.Sequential(
            nn.MaxPool3d(2),
            DownDoubleConv(in_channels, out_channels)
        )
    def forward(self, x):
        return self.layer(x)

class Up_DC(nn.Module):
    """
    Upsampling block in a 3D U-Net architecture.

    This module performs:
    - 3D upsampling (interpolation) to increase spatial resolution,
    - a 1x1 3D convolution to adjust the number of channels,
    - concatenation with the corresponding feature map from the encoder path (skip connection),
    - and a double 3D convolution (UpDoubleConv) to refine the merged features.

    This structure enables the network to combine deep contextual information with fine spatial details, improving reconstruction quality.

    Parameters:
    ----------
        in_channels (int): Number of input channels from the previous layer.
        out_channels (int): Number of output channels for the upsampled feature map.
    """
    def __init__(self, in_channels, out_channels):
        super(Up_DC, self).__init__()
        self.dim_output = out_channels
        self.layer1 = F.interpolate 
        self.layer2 = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.layer3 = UpDoubleConv(in_channels, out_channels)
    def forward(self, x, x_shortcut): # input : (input_channel, D/2, H/2, W/2)
        x = self.layer1(x, scale_factor=2) # (input_channel, D, H, W)  
        x = self.layer2(x) # (output_channel, D, H, W) 
        x = torch.cat((x_shortcut, x), dim=1) # (input_channel, D, H, W) due to concatenation 
        x = self.layer3(x) # (output_channel, D, H, W) 
        return x 

class UNet3D(nn.Module):
    """
    3D U-Net architecture.
    This model consists of a contracting path (downsampling) and an expansive path (upsampling) with skip connections.
    The contracting path captures context and reduces spatial dimensions, while the expansive path enables precise localization by combining features from the contracting path.

    Attributes:
        inc (nn.Module): Initial double convolution layer for input processing.
        down1 (nn.Module): First downsampling block.
        down2 (nn.Module): Second downsampling block.
        down3 (nn.Module): Third downsampling block.
        up3 (nn.Module): First upsampling block.
        up2 (nn.Module): Second upsampling block.
        up1 (nn.Module): Third upsampling block.
        out (nn.Conv3d): Final convolutional layer to produce the output segmentation map.
    """
    def __init__(self):
        super(UNet3D, self).__init__() # calling the parent class constructor (here nn.Module)
        self.inc = DownDoubleConv(1, 64) # input channel is 1 because we have one intensity channel #(64, 16, 32, 32)
        self.down1 = Down_DC(64, 128) 
        self.down2 = Down_DC(128, 256) 
        self.down3 = Down_DC(256, 512) 
        #self.down4 = Down_DC(512, 1024) # Possible to add is we need more depth
        #self.up4 = Up_DC(1024, 512)
        self.up3 = Up_DC(512, 256)
        self.up2 = Up_DC(256, 128) 
        self.up1 = Up_DC(128, 64) 
        self.out = nn.Conv3d(64, 1, kernel_size=1) 
    def forward(self, x):
        x1 = self.inc(x) # x1 = (64, 16, 32, 32)
        x2 = self.down1(x1) # x2 = (128, 8, 16, 16)
        x3 = self.down2(x2) # x3 = (256, 4, 8, 8)
        #x4 = self.down3(x3) # Possible to add is we need more depth
        x = self.down3(x3)
        #x = self.up4(x, x4)
        x = self.up3(x, x3)  # x = (256, 4, 8, 8)
        x = self.up2(x, x2) # x = (128, 8, 16, 16)
        x = self.up1(x, x1) # x = (64, 16, 32, 32)
        x = self.out(x) # x = (1, 16, 32, 32)
        y = torch.sum(x, 2, keepdim=False) #2/3e dimension car en réalité (8,1,16,32,32)
        return x, y