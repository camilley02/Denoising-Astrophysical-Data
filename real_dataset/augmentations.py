from real_dataset.config import config_dataset
import numpy as np

from monai.transforms import Compose, RandAffine, RandSpatialCrop, Resize, EnsureChannelFirst
from monai.transforms import RandAffined, RandSpatialCropd, Resized, EnsureChannelFirstd


def augmentation(shiftmax=5, shiftmax_depth=50):
    """
    Generate a sequence of data augmentations for 3D volumetric data.

    This function constructs a composed set of spatial transformations typically used in deep learning pipelines
    for 3D imaging tasks. It applies a resizing step to expand the input volume,
    followed by a random affine transformation (including rotation, translation, and scaling), and finally
    a random spatial crop that brings the volume back to its original size.

    The purpose is to introduce controlled spatial variations in the training data, improving model robustness
    to translation, rotation, and scale.

    Args:
        shiftmax (int): Maximum translation (in voxels) along the x and y axes.
        shiftmax_depth (int): Maximum translation (in voxels) along the z-axis (depth).

    Returns:
        transforms (Compose): A composed transformation pipeline including:
            - Resize: Expands the input volume to allow room for random shifts and rotations.
            - RandAffine: Applies a random affine transform (rotation around z, translation, scaling).
            - RandSpatialCrop: Randomly crops a region of interest matching the original input size.
    """
    sqrt2 = np.sqrt(2)
    safety_factor = 1.7
    extended_width = int(config_dataset['width'] * sqrt2 * safety_factor)
    extended_height = int(config_dataset['height'] * sqrt2 * safety_factor)
    extended_depth = int(config_dataset['depth'] * sqrt2 * safety_factor)

    transforms = Compose([
        Resize(
            spatial_size=(extended_width, extended_height, extended_depth),
            mode='trilinear'
        ),
        RandAffine(
            prob=1.0,
            rotate_range=(0, 0, 2 * np.pi),
            translate_range=(shiftmax, shiftmax, shiftmax_depth),
            scale_range=((0.0, 0.2), (0.0, 0.2), (0.0, 0.2)),
            mode='bilinear',
            padding_mode='zeros'
        ),
        RandSpatialCrop(
            roi_size=(config_dataset['width'], config_dataset['height'], config_dataset['depth']),
            random_center=True
        )
    ])
    return transforms


def augmentation_continuum(shiftmax=5, shiftmax_depth=50):
    """
    Generate a sequence of data augmentations for 3D volumetric data (continuum removing version).

    This function constructs a composed set of spatial transformations typically used in deep learning pipelines
    for 3D imaging tasks. It applies a resizing step to expand the input volume,
    followed by a random affine transformation (including rotation, translation, and scaling), and finally
    a random spatial crop that brings the volume back to its original size.

    The purpose is to introduce controlled spatial variations in the training data, improving model robustness
    to translation, rotation, and scale.

    Args:
        shiftmax (int): Maximum translation (in voxels) along the x and y axes.
        shiftmax_depth (int): Maximum translation (in voxels) along the z-axis (depth).

    Returns:
        transforms (Compose): A composed transformation pipeline including:
            - Resize: Expands the input volume to allow room for random shifts and rotations.
            - RandAffine: Applies a random affine transform (rotation around z, translation, scaling).
            - RandSpatialCrop: Randomly crops a region of interest matching the original input size.
    """
    sqrt2 = np.sqrt(2)
    safety_factor = 1.7
    extended_width = int(config_dataset['width'] * sqrt2 * safety_factor)
    extended_height = int(config_dataset['height'] * sqrt2 * safety_factor)
    extended_depth = int(config_dataset['depth'] * sqrt2 * safety_factor)

    transforms = Compose([
        Resized(
            keys=["image", "label"],
            spatial_size=(extended_width, extended_height, extended_depth),
            mode='trilinear'
        ),
        RandAffined(
            keys=["image", "label"],
            prob=1.0,
            rotate_range=(0, 0, 2 * np.pi),
            translate_range=(shiftmax, shiftmax, shiftmax_depth),
            scale_range=((0.0, 0.2), (0.0, 0.2), (0.0, 0.2)),
            mode='bilinear',
            padding_mode='zeros'
        ),
        RandSpatialCropd(
            keys=["image", "label"],
            roi_size=(config_dataset['width'], config_dataset['height'], config_dataset['depth']),
            random_center=True
        )
    ])
    return transforms
