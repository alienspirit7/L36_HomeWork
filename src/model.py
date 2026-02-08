"""
Model Building Module
=====================
Neural network architecture definitions and compilation.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.optimizers import Adam


def build_model(input_shape=784, num_classes=10, dropout_rate=0.2):
    """
    Build a fully connected neural network for MNIST classification.
    
    Architecture: Input(784) → Dense(512) → Dense(256) → Dense(128) → Output(10)
    """
    model = Sequential([
        Input(shape=(input_shape,), name='input_layer'),
        Dense(512, activation='relu', name='hidden_1'),
        Dropout(dropout_rate, name='dropout_1'),
        Dense(256, activation='relu', name='hidden_2'),
        Dropout(dropout_rate, name='dropout_2'),
        Dense(128, activation='relu', name='hidden_3'),
        Dropout(dropout_rate, name='dropout_3'),
        Dense(num_classes, activation='softmax', name='output')
    ], name='MNIST_Classifier')
    
    return model


def build_improved_model(input_shape=784, num_classes=10, dropout_rate=0.3):
    """
    Build an improved model with additional layer for hyperparameter comparison.
    """
    model = Sequential([
        Input(shape=(input_shape,), name='input_layer'),
        Dense(512, activation='relu', name='hidden_1'),
        Dropout(dropout_rate, name='dropout_1'),
        Dense(256, activation='relu', name='hidden_2'),
        Dropout(dropout_rate, name='dropout_2'),
        Dense(128, activation='relu', name='hidden_3'),
        Dropout(dropout_rate, name='dropout_3'),
        Dense(64, activation='relu', name='hidden_4'),
        Dropout(dropout_rate, name='dropout_4'),
        Dense(num_classes, activation='softmax', name='output')
    ], name='MNIST_Classifier_Improved')
    
    return model


def compile_model(model, learning_rate=0.001):
    """Compile model with Adam optimizer and categorical crossentropy."""
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print(f"\n✓ Model compiled (lr={learning_rate})")
    return model


def print_model_summary(model):
    """Display model architecture summary."""
    print("\n" + "=" * 50)
    print("MODEL ARCHITECTURE")
    print("=" * 50)
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")


if __name__ == "__main__":
    # Test model building
    model = build_model()
    compile_model(model)
    print_model_summary(model)
