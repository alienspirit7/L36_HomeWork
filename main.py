#!/usr/bin/env python3
"""
MNIST Handwritten Digit Classification
=======================================
Main script that orchestrates the complete deep learning pipeline.

Run: python main.py
"""

import os
import warnings
import numpy as np
import tensorflow as tf

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Import project modules
from src.data_loader import load_mnist, visualize_samples, preprocess_data
from src.model import build_model, build_improved_model, compile_model, print_model_summary
from src.training import train_model, plot_training_history, print_results, compare_models
from src.evaluation import predict_single, analyze_errors, plot_confusion_matrix


def main():
    """Execute the complete MNIST classification pipeline."""
    # Create output directory
    os.makedirs('output', exist_ok=True)
    
    print("\n" + "=" * 60)
    print("  MNIST HANDWRITTEN DIGIT CLASSIFICATION")
    print("=" * 60)
    print(f"TensorFlow: {tf.__version__}\n")
    
    # === SECTION 1: Load Data ===
    (X_train, y_train), (X_test, y_test) = load_mnist()
    visualize_samples(X_train, y_train)
    
    # === SECTION 2: Preprocess ===
    X_train_p, y_train_p, X_test_p, y_test_p = preprocess_data(
        X_train, y_train, X_test, y_test
    )
    
    # === SECTION 3 & 4: Build and Compile Model ===
    model = build_model()
    compile_model(model, learning_rate=0.001)
    print_model_summary(model)
    
    # === SECTION 5: Train ===
    history = train_model(model, X_train_p, y_train_p, epochs=20)
    plot_training_history(history)
    test_loss1, test_acc1 = print_results(history, model, X_test_p, y_test_p)
    
    # === SECTION 6: Prediction ===
    predict_single(model, X_test, X_test_p, y_test, digit=7)
    
    # === SECTION 7: Error Analysis ===
    y_pred = analyze_errors(model, X_test, X_test_p, y_test)
    plot_confusion_matrix(y_test, y_pred)
    
    # === SECTION 8: Hyperparameter Optimization ===
    print("\n" + "=" * 60)
    print("TRAINING IMPROVED MODEL")
    print("=" * 60)
    
    model_improved = build_improved_model(dropout_rate=0.3)
    compile_model(model_improved, learning_rate=0.0005)
    history_improved = train_model(model_improved, X_train_p, y_train_p, epochs=25)
    test_loss2, test_acc2 = print_results(
        history_improved, model_improved, X_test_p, y_test_p
    )
    compare_models(test_acc1, test_acc2, test_loss1, test_loss2)
    
    print("\n" + "=" * 60)
    print("✓ PIPELINE COMPLETE")
    print("=" * 60)
    print("Generated files in output/:")
    for f in os.listdir('output'):
        print(f"  • {f}")


if __name__ == "__main__":
    main()
