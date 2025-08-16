import numpy as np

class GaussianNoise:
    """
    Gaussian Noise that adjusts noise to match a target SNR (linear or dB).
    
    Parameters:
    ----------
        snr : Target SNR (can be linear, e.g. 3) or in dB
        is_db : If True, interprets snr as decibels. If False, as linear ratio.
        seed : Optional random seed
    """
    def __init__(self, snr, is_db=False, seed=None):
        if is_db:
            self.snr_db = snr
            self.snr_linear = 10 ** (snr / 10)
        else:
            self.snr_linear = snr
            self.snr_db = 10 * np.log10(snr)
        
        self.seed = seed if seed is not None else np.random.randint(0, 10000)
        np.random.seed(self.seed)

    def generate(self, clean):
        """
        Generate Gaussian noise with the same shape as `clean` that matches the target SNR.

        Parameters:
        ----------
            clean : np.ndarray (or tensor converted to np)
                Clean input signal

        Returns:
        -------
            noise : np.ndarray
                Noise array to add to `clean`
        """
        signal_power = np.mean(clean ** 2)
        noise_power = signal_power / self.snr_linear
        sigma = np.sqrt(noise_power)
        
        noise = np.random.normal(loc=0.0, scale=sigma, size=clean.shape)
        return noise
