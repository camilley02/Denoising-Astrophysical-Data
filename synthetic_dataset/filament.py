import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import Polynomial
from matplotlib import cm
from mpl_toolkits.mplot3d import axes3d
from scipy.ndimage import convolve

class Filament:
    """
    Synthetic data that represents a filament in 3D

    Parameters:
    ----------
        width, height, depth (ints): dimensions of the simulated data
        coeffs_polynomial (list): coefficients of the polynomial that defines the filament's shape
        t (numpy array or None) : parameter that varies between 0 and 1 to compute the coordinates of the filament
            If None, it is set to np.linspace(0, 1, 1000) (1000 points between 0 and 1)
    """
    def __init__(
        self,
        width = 32,
        height = 32,
        depth = 16,
        coeffs_polynomial = [
        0.3, # a0
        0.9, -1.5, 2.1, -1.8, 0.9, -0.2, 0.2 # a7
    ],
        t = None
    ):
        self.width = width
        self.height = height
        self.depth = depth
        self.polynomial = Polynomial(coeffs_polynomial)
        if t is None:
           t = np.linspace(0, 1, 1000) #TODO on devrait changer les frontières du genre (0.1, 0.99, 1000) pour éviter les intensités plus fortes au niveau de la bordure
                                        # Pas important, ne change pas grand chose car on a déjà réduit pour les axes y et z      
        self.t = t
        self.x = np.zeros_like(self.t)
        self.y = np.zeros_like(self.t)
        self.z =  np.zeros_like(self.t)
        self.volume = np.zeros((width, height, depth), dtype=np.float32)
        self.x_noisy = None
        self.y_noisy = None
        self.z_noisy = None

    def compute_coordinates(self):
        """
        Compute filament's coordinates with the normalised polynomial with respect to the dimensions of the simulated data (width, height, depth)
        """
        self.x = self.width * self.t
        self.y = self.height * self.polynomial(self.t)
        self.z = self.depth * self.polynomial(self.t)

    def coords_to_volume(self):
        """
        Convert the filament's coordinates to a 3D volume representation
        """
        # Reset the volume
        self.volume.fill(0)

        # We put ones in the volume where the filament goes
        # round : we need integer coordinates to pass them as array argument -> # TODO : TROUVER UNE SOLUTION (perte d'info)
        # clip : Values (indexes) are limited between 0 and width/height/depth -1 (to have an array with the good dimensions) -> the values that are too big, they become width-1, if too small : become 0
        ix = np.clip(np.round(self.x).astype(int), 0, self.width-1)
        iy = np.clip(np.round(self.y).astype(int), 0, self.height-1)
        iz = np.clip(np.round(self.z).astype(int), 0, self.depth-1)
        for xi, yi, zi in zip(ix, iy, iz):
            self.volume[xi, yi, zi] = 1.0 # TODO : attention met la valeur à 1.0 donc ne s'applique que pour les points d'intensité 1.0
                                            # Pas urgent car juste un dataset provisoire
        return self.volume

    def thicken(self, gaussian_kernel, threshold_ratio = 0.1):
        """
        Thicken the filament by convolving the filament with a gaussian kernel
        Args:
        ----
            gaussian_kernel (numpy array) : gaussian kernel to convolve with
            threshold_ratio (float): ratio to determine the threshold for visible points (default is 0.1)
        """
        conv = convolve(self.volume, gaussian_kernel, mode='reflect', cval=0.0, origin=0)


        # Seuil pour ne garder que les points « visibles »
        threshold = conv.max() * threshold_ratio
        points = np.where(conv > threshold) # return indexes of the array's elements that satisfy the condition (here we have the coordinates x, y and z where the threshold is exceeded
        self.x, self.y, self.z = points  # already arrays of same size

        return conv, points

    def plot(self, coords = None, f = None, title = None) : # TODO : à retirer à la fin car inutile mais bien pour le moment si besoin de visualiser le filament non épaissi ou qqch
        fig = plt.figure(figsize=(8,6))
        ax  = fig.add_subplot(1,1,1, projection='3d')

        #axis y et z inversed in matplotlib with respect to the representation that I thought (pas forcément utile d'échanger car on peut bouger la représentation)
        ax.set_xlim(0, self.width) # x varies between 0 and width but is a vector of size 1000
        ax.set_zlim(0, self.height)
        ax.set_ylim(0, self.depth)

        ax.set_xlabel(f'X (0→{self.width})')
        ax.set_zlabel(f'Y (0→{self.height})')
        ax.set_ylabel(f'Z (0→{self.depth})')
        ax.set_title(title or "Filament 3D")

        if coords is None:
            # plot 3D curve
            ax.plot(self.x, self.z, self.y, linewidth=2) # plot the curve that link (x[0], y[0], z[0]) to (x[1], y[1], z[1]) etc.

        else:
            # plot colored scatter
            # swap y and z for the convention chosen
            x, y, z = coords
            sc = ax.scatter(
                x,
                z,         # Z → axis Y
                y,         # Y → axis Z
                c=f[coords],   # color according to the intensity of f   EVENTUELLEMENT MODIFIER LA FORME DE F POUR LE NIVEAU DE COULEUR
                cmap='inferno',
                s=1,           # points size
                alpha=0.7
            )
            plt.colorbar(sc, pad=0.1, label='intensité convoluée')

        plt.tight_layout()
        plt.show()