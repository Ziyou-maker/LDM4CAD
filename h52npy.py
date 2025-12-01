import numpy as np
import h5py

def process_data(file_path, save_path):
    """
    h5→npy
    """
    with h5py.File(file_path, 'r') as fp:
        latent_vectors = fp['train_zs'][:]

    print(f"Latent vectors shape: {latent_vectors.shape}")
    np.save(save_path, latent_vectors)
    print(f"Latent vectors saved to {save_path}")

if __name__ == "__main__":
    file_path = "../..all_zs_ckpt1000.h5" # the path of all_zs_ckpt1000.h5 
    save_path = "../..latent_vectors.npy"  # set the target storage address of latent_vectors.npy
    process_data(file_path, save_path)