import numpy as np
from tqdm import tqdm

def remove_continuum(cube):
    """
        Remove continuum component pixel by pixel
    """
    # cube shape: (H, W, D)
    cube = cube.copy()
    H, W, D = cube.shape

    # Flatten spatial dimensions
    spectra = cube.reshape(-1, D)  # shape (H*W, D)

    for _ in range(4):
        med = np.nanmedian(spectra, axis=1, keepdims=True)  # shape (H*W, 1)
        std = np.nanstd(spectra, axis=1, ddof=1, keepdims=True)
        lower = med - 4 * std
        upper = med + 4 * std
        mask = (spectra < lower) | (spectra > upper)
        spectra = np.where(mask, np.nan, spectra)

    # Replace NaN values with 0 for median (if some medians are NaN)
    final_meds = np.nanmedian(spectra, axis=1)
    final_meds = np.where(np.isnan(final_meds), 0, final_meds)

    # Substract median from each spectrum (reshape cube to (H*W, D) and add new dimension to final_meds to adapt to (H*W, D))
    result = cube.reshape(-1, D) - final_meds[:, np.newaxis]
    return result.reshape(H, W, D).astype(np.float32)