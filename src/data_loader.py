"""
Data Loading and Preprocessing Module
=====================================
Handles MNIST dataset loading, exploration, and preprocessing.
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical


def load_mnist():
    """Load and return the MNIST dataset with basic info."""
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    print("=" * 50)
    print("MNIST DATASET LOADED")
    print("=" * 50)
    print(f"Training: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    print(f"Image size: {X_train.shape[1]}x{X_train.shape[2]} pixels")
    print(f"Classes: {np.unique(y_train)}")
    
    return (X_train, y_train), (X_test, y_test)


def visualize_samples(X_train, y_train, grid_size=4):
    """Display a grid of random MNIST samples."""
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    fig.suptitle(f'Random MNIST Samples ({grid_size}x{grid_size} Grid)', 
                 fontsize=14, fontweight='bold')
    
    indices = np.random.choice(len(X_train), grid_size**2, replace=False)
    
    for idx, ax in enumerate(axes.flatten()):
        ax.imshow(X_train[indices[idx]], cmap='gray')
        ax.set_title(f'Label: {y_train[indices[idx]]}')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('output/mnist_samples.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Saved: output/mnist_samples.png")


def preprocess_data(X_train, y_train, X_test, y_test, num_classes=10):
    """
    Apply preprocessing: normalization, one-hot encoding, flattening.
    
    Returns preprocessed data ready for training.
    """
    print("\n" + "=" * 50)
    print("PREPROCESSING")
    print("=" * 50)
    
    # Normalize pixel values to [0, 1]
    X_train_norm = X_train.astype('float32') / 255.0
    X_test_norm = X_test.astype('float32') / 255.0
    print(f"1. Normalized: [0-255] → [0-1]")
    
    # One-hot encode labels
    y_train_enc = to_categorical(y_train, num_classes)
    y_test_enc = to_categorical(y_test, num_classes)
    print(f"2. One-hot encoded: {y_train.shape} → {y_train_enc.shape}")
    
    # Flatten images
    X_train_flat = X_train_norm.reshape(X_train_norm.shape[0], -1)
    X_test_flat = X_test_norm.reshape(X_test_norm.shape[0], -1)
    print(f"3. Flattened: {X_train.shape} → {X_train_flat.shape}")
    
    return X_train_flat, y_train_enc, X_test_flat, y_test_enc


if __name__ == "__main__":
    # Test the module
    (X_train, y_train), (X_test, y_test) = load_mnist()
    visualize_samples(X_train, y_train)
    X_train_p, y_train_p, X_test_p, y_test_p = preprocess_data(
        X_train, y_train, X_test, y_test
    )
