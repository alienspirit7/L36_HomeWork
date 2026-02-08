"""
Training Module
===============
Model training and history visualization.
"""

import matplotlib.pyplot as plt


def train_model(model, X_train, y_train, epochs=20, batch_size=128, 
                validation_split=0.1, verbose=1):
    """
    Train the model and return training history.
    """
    print("\n" + "=" * 50)
    print("TRAINING")
    print("=" * 50)
    print(f"Epochs: {epochs} | Batch: {batch_size} | Val Split: {validation_split}")
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=verbose
    )
    
    print("\n✓ Training completed!")
    return history


def plot_training_history(history, save_path='output/training_history.png'):
    """Plot loss and accuracy curves for training and validation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = len(history.history['loss'])
    
    # Loss plot
    axes[0].plot(history.history['loss'], 'b-', lw=2, label='Training')
    axes[0].plot(history.history['val_loss'], 'r-', lw=2, label='Validation')
    axes[0].set_title('Loss Over Epochs', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, epochs-1])
    
    # Accuracy plot
    axes[1].plot(history.history['accuracy'], 'b-', lw=2, label='Training')
    axes[1].plot(history.history['val_accuracy'], 'r-', lw=2, label='Validation')
    axes[1].set_title('Accuracy Over Epochs', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, epochs-1])
    axes[1].set_ylim([0.9, 1.0])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Saved: {save_path}")


def print_results(history, model, X_test, y_test):
    """Print final training results and test evaluation."""
    print("\n" + "-" * 40)
    print("RESULTS")
    print("-" * 40)
    print(f"Train Accuracy: {history.history['accuracy'][-1]*100:.2f}%")
    print(f"Val Accuracy:   {history.history['val_accuracy'][-1]*100:.2f}%")
    
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy:  {test_acc*100:.2f}%")
    return test_loss, test_acc


def compare_models(test_acc1, test_acc2, test_loss1, test_loss2):
    """Print comparison table between original and improved models."""
    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)
    print(f"{'Metric':<20} {'Original':>12} {'Improved':>12}")
    print("-" * 50)
    print(f"{'Test Accuracy':<20} {test_acc1*100:>11.2f}% {test_acc2*100:>11.2f}%")
    print(f"{'Test Loss':<20} {test_loss1:>12.4f} {test_loss2:>12.4f}")
    
    improvement = (test_acc2 - test_acc1) * 100
    symbol = "+" if improvement > 0 else ""
    print(f"\nImprovement: {symbol}{improvement:.2f}%")
