import numpy as np
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import axes3d

class GaussianKernel :
    """
    Gaussian Kernel which is used to give thickness to the filament

    Parameters:
    ----------
        size (int) : Size of the kernel (default is 8)
        mu (array-like) : Mean of the Gaussian distribution (default is a zero vector of size 3)
        sigma (array-like) : Standard deviation of the Gaussian distribution (default is a vector of ones multiplied by 0.25)
    """
    def __init__(
        self,
        size = 8,
        mu = None,
        sigma = None
    ):
        self.size = 8
        self.mu = mu if mu is not None else np.zeros(3)
        self.sigma = sigma if sigma is not None else np.ones(3)*0.25
        self.kernel = None

    def generate(self):
        x, y, z = np.mgrid[-1.0:1.0:self.size*1j, -1.0:1.0:self.size*1j, -1.0:1.0:self.size*1j]
        # Need an (N, 3) array of (x, y, z) pairs.
        xyz = np.column_stack([x.flat, y.flat, z.flat])

        covariance = np.diag(self.sigma**2)

        z = multivariate_normal.pdf(xyz, mean=self.mu, cov=covariance)

        z /= np.sum(z)

        # Reshape back to a (8, 8) grid.
        kernel = z.reshape(x.shape)

        self.kernel = kernel
        return self.kernel


    def plot(self) :
        """
        Plot the Gaussian kernel
        """
        plt.figure()
        plt.imshow(self.kernel[:,:,self.size//2], clim=[0, self.kernel.max()])
        plt.colorbar()
        plt.title(f"Kernel slice {self.size//2}")
        plt.show()


class GaussianNoise:
    """
    Gaussian Noise that noise the synthetic filament.

    Parameters:
    ----------
        mu : Mean of the Gaussian noise (default is 0)
        sigma : Standard deviation of the Gaussian noise (default is 0.1)
    """
    def __init__(self, mu = 0, sigma = 0.1, seed=None):
        self.mu = mu
        self.sigma = sigma
        self.seed = seed if seed is not None else np.random.randint(0, 10000)

    def generate(self, width, height, depth, scaling_patch):
        #rng = np.random.default_rng(self.seed)
        #noise = rng.normal(self.mu, self.sigma, (width, height, depth))
        noise = np.random.standard_normal(size=(width, height, depth)) * scaling_patch # scaling_patch = np.expand_dims(np.sum(cube, axis=2), axis = 2) * 0.002 
        return noise
