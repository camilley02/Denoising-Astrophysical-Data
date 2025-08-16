import numpy as np
import orcs.process
import orb

def remove_sky(cube_data, cube, fmin, fmax):
    sky_spectrum = cube.get_spectrum(100, 100, 50, median=True, mean_flux=True).data.real
    sky_spectrum = sky_spectrum[int(fmin)+10:int(fmax)-10]
    return cube_data - sky_spectrum

def remove_continuum(cube_cleared_without_sky):
    width, height, depth = cube_cleared_without_sky.shape
    cube_cleared = np.zeros((width, height, depth), dtype=np.float32)
    for x in range(tqdm(width)):
        for y in range(height):
            dist_cont = cube_cleared_without_sky[x, y, :]
            for _ in range(4):
                _med = np.nanmedian(dist_cont)
                _std = orb.utils.stats.unbiased_std(dist_cont)
                dist_cont[dist_cont < _med - 4 * _std] = np.nan
                dist_cont[dist_cont > _med + 4 * _std] = np.nan
            _med = 0 if np.all(np.isnan(dist_cont)) else np.nanmedian(dist_cont)
            spec_cleared = cube_cleared_without_sky[x, y, :] - _med
            cube_cleared[x, y, :] = spec_cleared
    return cube_cleared
