from real_dataset.config import config_dataset
from monai.transforms import Compose, RandSpatialCrop, Resize, RandAffine
import numpy as np

def augmentation_3d(shiftmax=5, shiftmax_depth=50):
    transforms = Compose([
        # Transformation affine : rotation possible jusque 360degrés (2pi radians), translation possible sur shiftmax, zoom possible jusqu'à x1.2
        RandAffine(
            prob=1.0,
            rotate_range=(0,0, 2*np.pi), #ne tourne que autour de l'axe z car sinon padding par des 0 au niveau des canaux + inutiles
            translate_range=(shiftmax, shiftmax, shiftmax_depth),
            scale_range=((0.0,0.2), (0.0, 0.2), (0.0, 0.2)),
            mode='bilinear',
            padding_mode='zeros'
        ),

        # Resize the transformed patch to the dimensions to enter the model
        Resize(
            spatial_size=(config_dataset['width'], config_dataset['height'], config_dataset['depth']),
            mode='trilinear'
        )
    ])
    return transforms