import matplotlib.pyplot as plt
import numpy as np
import torch
import random

def plot_volume_tensor(volume_tensor, threshold=0.01, title="Volume", savepath=None):
    """
    Plot a 3D volume tensor as a scatter plot.
    Args:
    ----
        volume_tensor (torch.Tensor): 3D tensor of shape (1, depth, height, width).
        threshold (float): Threshold to determine which voxels to plot.
        title (str): Title of the plot.
        savepath (str): Path to save the plot. If None, the plot will be only displayed.
    """
    volume = volume_tensor.squeeze(0).numpy()  # shape (depth, height, width) (remove the channel dimension)
    # Get the coordinates of the voxels above the threshold
    coords = np.where(volume > threshold)
    # Extract the intensities of the voxels above the threshold
    intensities = volume[coords]

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(1,1,1, projection='3d')

    ax.set_xlim(0, volume.shape[2]) # need to permute the dimensions to match the 3D plot
    ax.set_ylim(0, volume.shape[1])
    ax.set_zlim(0, volume.shape[0])

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)

    sc = ax.scatter(
        coords[2], coords[1], coords[0],
        c=intensities,
        cmap='inferno',
        s=2,
        alpha=0.7,
        vmin = 0.0,
        vmax = np.nanpercentile(intensities, 99) if len(intensities) > 0 else 1.0
    )

    plt.colorbar(sc, pad=0.1, label='Intensité')
    plt.tight_layout()

    # Save and show the plot
    if savepath is not None:
        plt.savefig(savepath)
    plt.show()
    plt.close()

def print_logs(dataset_type: str, logs: dict):
    """
    Print the logs.

    Args
    ----
        dataset_type: Either "Train", "Eval", "Test" type.
        logs: Containing the metric's name and value.
    """
    desc = [
        f'{name}: {value:.4f}'
        for name, value in logs.items()
    ]
    desc = '\t'.join(desc) # Join the metrics with tabulation
    desc = f'{dataset_type} -\t' + desc # Add the dataset type at the beginning
    desc = desc.expandtabs(5) # Expand the tabulation to 5 spaces
    print(desc)

def plot_history(history, nb_epochs, savepath=None, loss=2):
    """
    Plot the training and validation history/metrics.
    Args:
    ----
        history (dict): Dictionary containing training and validation metrics for each epoch.
        nb_epochs (int): Number of epochs.
        savepath (str): Path to save the plot. If None, the plot will be displayed only.
        loss (int): If 2, plot the cube and map losses separately.
    """
    if loss==2:
        metrics = [
            ("train_loss_cube", "val_loss", "Loss"),
            ("train_accuracy_cube", "val_accuracy", "Accuracy"),
            ("train_ssim_cube", "val_ssim", "SSIM"),
            ("train_pnsr_cube", "val_pnsr", "PNSR"),
            ("train_loss_map", "map_val_loss", "Map Loss"),
            ("train_accuracy_map", "map_val_accuracy", "Map Accuracy"),
            ("train_ssim_map", "map_val_ssim", "Map SSIM"),
            ("train_pnsr_map", "map_val_pnsr", "Map PNSR"),
        ]
    else :
        metrics = [
            ("train_loss", "val_loss", "Loss"),
            ("train_accuracy", "val_accuracy", "Accuracy"),
            ("train_ssim", "val_ssim", "SSIM"),
            ("train_pnsr", "val_pnsr", "PNSR"),
        ]
    epochs = range(1, nb_epochs+1)
    plt.figure(figsize=(16,16))

    for i, (train_key, val_key, title) in enumerate(metrics, 1):
        plt.subplot(4, 2, i)
        plt.plot(epochs, history[train_key], label="Train")
        plt.plot(epochs, history[val_key], label="Validation")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.yscale("log")
        plt.legend()

    plt.tight_layout()
    if savepath is not None:
        plt.savefig(savepath)
    plt.show()
    plt.close()


def plot_map(mapp, title, savepath=None):
    mapp = mapp[0]
    med = np.nanmedian(mapp)

    print("med :", med)
    
    plt.figure()
    plt.imshow(mapp.T, origin='lower', cmap='viridis', vmin=med-2, vmax=med+2)
    plt.colorbar(label="Intensité")
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    if savepath is not None:
        plt.savefig(savepath)
    plt.show()
    plt.close()

def plot_normalized_map_directly(mapp, title, savepath=None):
    med = torch.nanmedian(mapp)

    print("med :", med)
    
    plt.figure()
    plt.imshow(mapp.T, origin='lower', cmap='viridis', vmin=med-4, vmax=med+4)
    plt.colorbar(label="Intensité")
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    if savepath is not None:
        plt.savefig(savepath)
    plt.show()
    plt.close()


def plot_map_directly(mapp, title, savepath=None):
    med = torch.nanmedian(mapp)

    print("med :", med)
    
    plt.figure()
    plt.imshow(mapp.T, origin='lower', cmap='viridis', vmin=med-2e-16, vmax=med+8e-16)
    plt.colorbar(label="Intensité")
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    if savepath is not None:
        plt.savefig(savepath)
    plt.show()
    plt.close()

def plot_reconstructed_map_directly(mapp, title, savepath=None):
    med = torch.nanmedian(mapp)

    print("med :", med)
    
    plt.figure()
    plt.imshow(mapp.T, origin='lower', cmap='viridis', vmin=med-0.5e-15, vmax=med+1.5e-15)
    plt.colorbar(label="Intensité")
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    if savepath is not None:
        plt.savefig(savepath)
    plt.show()
    plt.close()

def normalize_map(x):
    min_val = x.amin(dim=(1,2,3), keepdim=True)
    max_val = x.amax(dim=(1,2,3), keepdim=True)
    return (x - min_val) / (max_val - min_val)

    
def denormalize(patch, p01, p99):
    return (patch * (p99 - p01)) + p01

def plot_intensities(cube, clean_cube, n=1000, savepath=None):
    width, height, depth = cube.shape

    # Randomly sample n positions in the cube
    x = [random.randint(0, width - 1) for _ in range(n)]
    y = [random.randint(0, height - 1) for _ in range(n)]
    z = [random.randint(0, depth - 1) for _ in range(n)]

    # Extract intensities at sampled positions
    original_intensities = cube[x, y, z]
    reconstructed_intensities = clean_cube[x, y, z]

    # Scatter plot
    plt.figure(figsize=(6, 6))
    plt.scatter(original_intensities, reconstructed_intensities, alpha=0.5)
    
    # Adding a line for visualize the perfect reconstruction
    line = np.linspace(
        min(original_intensities.min(), reconstructed_intensities.min()),
        max(original_intensities.max(), reconstructed_intensities.max()),
        100
    )
    plt.plot(line, line, 'r--', label='Perfect match')

    # Axis labels and title
    plt.xlabel("Original Intensities")
    plt.ylabel("Reconstructed Intensities")
    plt.title("Reconstruction Performance")
    plt.legend()

    # Saving and showing the plot
    if savepath:
        plt.savefig(savepath)
    plt.show()
