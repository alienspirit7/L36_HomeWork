"""
Evaluation Module
=================
Prediction, error analysis, and confusion matrix visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def predict_single(model, X_test, X_test_flat, y_test, digit=7):
    """Make prediction on a specific digit and visualize results."""
    indices = np.where(y_test == digit)[0]
    idx = np.random.choice(indices)
    
    probs = model.predict(X_test_flat[idx:idx+1], verbose=0)
    pred = np.argmax(probs)
    conf = probs[0][pred] * 100
    
    print(f"\n--- Prediction Sample #{idx} ---")
    print(f"Actual: {y_test[idx]} | Predicted: {pred} | Confidence: {conf:.1f}%")
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(X_test[idx], cmap='gray')
    axes[0].set_title(f'Actual: {y_test[idx]}')
    axes[0].axis('off')
    
    colors = ['green' if i == pred else 'steelblue' for i in range(10)]
    axes[1].bar(range(10), probs[0]*100, color=colors)
    axes[1].set_xlabel('Digit')
    axes[1].set_ylabel('Probability (%)')
    axes[1].set_title(f'Predicted: {pred} ({conf:.1f}%)')
    axes[1].set_xticks(range(10))
    
    plt.tight_layout()
    plt.savefig('output/prediction.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Saved: output/prediction.png")


def analyze_errors(model, X_test, X_test_flat, y_test, num_display=25):
    """Find and visualize misclassified images."""
    y_pred = np.argmax(model.predict(X_test_flat, verbose=0), axis=1)
    errors = np.where(y_pred != y_test)[0]
    
    print(f"\n" + "=" * 50)
    print("ERROR ANALYSIS")
    print("=" * 50)
    print(f"Misclassified: {len(errors)} / {len(y_test)} ({len(errors)/len(y_test)*100:.2f}%)")
    
    # Plot grid of errors
    n = min(num_display, len(errors))
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows*2.5))
    fig.suptitle('Misclassified (Red=Pred, Blue=True)', fontsize=12, fontweight='bold')
    
    sample_errors = np.random.choice(errors, n, replace=False)
    for idx, ax in enumerate(axes.flatten()):
        if idx < n:
            i = sample_errors[idx]
            ax.imshow(X_test[i], cmap='gray')
            ax.set_title(f'P:{y_pred[i]}', color='red', fontsize=9, loc='left')
            ax.text(0.95, 0.95, f'T:{y_test[i]}', color='blue', fontsize=9,
                   transform=ax.transAxes, va='top', ha='right', fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('output/misclassified.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Saved: output/misclassified.png")
    return y_pred


def plot_confusion_matrix(y_test, y_pred):
    """Generate and plot the 10x10 confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix\n(Diagonal = Correct)', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('output/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Saved: output/confusion_matrix.png")
    
    # Print top confusions
    print("\nTop Misclassifications:")
    cm_copy = cm.copy()
    np.fill_diagonal(cm_copy, 0)
    for _ in range(5):
        i, j = np.unravel_index(np.argmax(cm_copy), cm_copy.shape)
        if cm_copy[i, j] > 0:
            print(f"  {i} → {j}: {cm_copy[i, j]} times")
            cm_copy[i, j] = 0
