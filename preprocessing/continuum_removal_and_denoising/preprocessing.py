import orcs.process
import orb

def remove_sky(cube_data, cube, fmin, fmax):
    """
    Remove the sky background from the cube data.

    Args:
    ----
        cube_data (numpy.ndarray): The data of the cube, shape (W, H, D).
        cube (orcs.process.Cube): The cube object containing the spectrum method.
        fmin (float): The minimum frequency to consider for the sky spectrum. (from cube.get_filter_range_pix())
        fmax (float): The maximum frequency to consider for the sky spectrum. (from cube.get_filter_range_pix())
    """
    # Adapt the region (100,100) of the cube to the sky spectrum of your cube (depending on the cube, here are the values for the Crab Nebula cube)
    sky_spectrum = cube.get_spectrum(100, 100, 50, median=True, mean_flux=True).data.real
    sky_spectrum = sky_spectrum[int(fmin)+10:int(fmax)-10]
    return cube_data - sky_spectrum