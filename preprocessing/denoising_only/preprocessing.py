import numpy as np
import orcs.process
import orb
from tqdm import tqdm

def remove_sky(cube_data, cube, fmin, fmax, x_sky, y_sky):
    """
        Remove sky spectrum from the cube data.
    Args :
    ------
        cube_data (np.ndarray) : Cube data from which to remove the sky spectrum.
        cube (orb.Cube) : Cube object containing the spectrum data.
        fmin (float) : Minimum frequency for the sky spectrum due to rectangular function of SITELLE's filters.
        fmax (float) : Maximum frequency for the sky spectrum due to rectangular function of SITELLE's filters.
    """
    sky_spectrum = cube.get_spectrum(x_sky, y_sky, 50, median=True, mean_flux=True).data.real
    sky_spectrum = sky_spectrum[int(fmin)+10:int(fmax)-10]
    return cube_data - sky_spectrum

def remove_continuum(cube):
    """
        Remove continuum component pixel by pixel from the data cube

    Args:
    ------
        cube (np.ndarray) : Cube data from which to remove the continuum.
    Returns:
    -------
        np.ndarray : Cube data with continuum removed.
    """
    # Cube shape: (W, H, D)
    cube = cube.copy()
    W, H, D = cube.shape

    # Flatten spatial dimensions
    spectra = cube.reshape(-1, D)  # shape (W*H, D)

    for _ in range(4):
        med = np.nanmedian(spectra, axis=1, keepdims=True)  # shape (W*H, 1)
        std = np.nanstd(spectra, axis=1, ddof=1, keepdims=True)
        lower = med - 4 * std
        upper = med + 4 * std
        mask = (spectra < lower) | (spectra > upper)
        spectra = np.where(mask, np.nan, spectra)

    # Replace NaN values with 0 for median (if some medians are NaN)
    final_meds = np.nanmedian(spectra, axis=1)
    final_meds = np.where(np.isnan(final_meds), 0, final_meds)

    # Substract median from each spectrum (reshape cube to (W*H, D) and add new dimension to final_meds to adapt to (W*H, D))
    result = cube.reshape(-1, D) - final_meds[:, np.newaxis]
    return result.reshape(W, H, D).astype(np.float32)