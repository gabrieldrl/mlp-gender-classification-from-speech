"""
Gender Classification Neural Network Model

This module defines a Multi-Layer Perceptron (MLP) for binary gender classification
from voice audio. The model takes MFCC features as input and outputs a probability
indicating male (1.0) or female (0.0).
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_gender_classifier(input_shape=(13, 40)):
    """
    Build a Multi-Layer Perceptron for gender classification.
    
    Args:
        input_shape (tuple): Expected input shape of MFCC features. 
                             Default is (13, 40) representing 13 MFCC coefficients
                             over 40 time steps.
    
    Returns:
        keras.Model: Compiled neural network model ready for training.
    """
    
    model = keras.Sequential([
        layers.Flatten(input_shape=input_shape),
        
        # layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0001), name='dense_128'),
        layers.Dense(256, activation='relu', name='dense_256'),
        layers.Dropout(0.1),
        
        # layers.Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0001), name='dense_64'),
        layers.Dense(128, activation='relu', name='dense_128'),
        layers.Dropout(0.1),

        layers.Dense(64, activation='relu', name='dense_64'),
        layers.Dropout(0.1),
        
        layers.Dense(1, activation='sigmoid', name='output'),
    ])
    
    model.compile(
        loss='binary_crossentropy',
        metrics=['accuracy'],
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    )
    
    return model


if __name__ == "__main__":
    model = build_gender_classifier()
    
    print("Gender Classification Model Architecture:")
    print("=" * 60)
    model.summary()
    print("=" * 60)
    print("\nModel Details:")
    print(f"Input Shape: (13, 40)")
    print(f"Total Parameters: {model.count_params():,}")


