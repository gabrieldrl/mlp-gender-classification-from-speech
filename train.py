"""
Train Gender Classification Model

Trains the model on train_set.h5, validates on eval_set.h5, 
and evaluates on test_set.h5.
"""

import h5py
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import os
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from model import build_gender_classifier


# ============================================================================
# HYPERPARAMETERS
# ============================================================================
EPOCHS = 50
BATCH_SIZE = 100
EARLY_STOPPING_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 3
LR_SCHEDULER_MIN_LR = 1e-7
# ============================================================================


def load_data_from_h5(h5_path):
    """
    Load features and labels from HDF5 file.
    
    Args:
        h5_path (str): Path to HDF5 file
        
    Returns:
        tuple: (features, labels) where features is (n_samples, 13, 40)
    """
    with h5py.File(h5_path, 'r') as hf:
        n_samples = hf.attrs['n_samples']
        features = np.zeros((n_samples, 13, 40))
        labels = np.zeros(n_samples)
        
        for idx in range(n_samples):
            key = f'sample_{idx:06d}'
            if key in hf['features']:
                features[idx] = hf['features'][key][:]
            labels[idx] = 1 if hf['labels'][idx].decode() == 'male_masculine' else 0
    
    return features, labels


def get_model_architecture_data(model):
    """
    Extract network architecture information from the model.
    
    Args:
        model: Keras model
        
    Returns:
        list: Architecture data formatted for table
    """
    arch_data = [['Layer', 'Type', 'Units', 'Activation', 'Params']]
    
    for idx, layer in enumerate(model.layers, 1):
        layer_type = layer.__class__.__name__
        
        # Get units (neurons)
        if hasattr(layer, 'units'):
            units = str(layer.units)
        elif layer_type == 'Flatten':
            # For Flatten, show the expected output size (13 * 40 = 520)
            units = '520'
        else:
            units = '-'
        
        # Get activation
        if hasattr(layer, 'activation'):
            activation = layer.activation.__name__ if layer.activation else '-'
        else:
            activation = '-'
        
        # Get dropout rate
        if layer_type == 'Dropout':
            activation = f'{layer.rate:.2f}'
        
        # Get parameters
        params = f'{layer.count_params():,}'
        
        arch_data.append([str(idx), layer_type, units, activation, params])
    
    return arch_data


def train_model():
    project_root = '/Users/gabriellam/Desktop/mlp-gender-detection-from-speech/'
    augmented_dir = os.path.join(project_root, 'datasets/augmented/')
    
    print("=" * 70)
    print("LOADING DATA")
    print("=" * 70)
    
    # Load datasets
    print("\nLoading training data...")
    X_train, y_train = load_data_from_h5(os.path.join(augmented_dir, 'train_set.h5'))
    print(f"  Train: {X_train.shape}, Labels: {y_train.shape}")
    
    print("Loading eval data...")
    X_eval, y_eval = load_data_from_h5(os.path.join(augmented_dir, 'eval_set.h5'))
    print(f"  Eval: {X_eval.shape}, Labels: {y_eval.shape}")
    
    print("Loading test data...")
    X_test, y_test = load_data_from_h5(os.path.join(augmented_dir, 'test_set.h5'))
    print(f"  Test: {X_test.shape}, Labels: {y_test.shape}")
    
    print("\n" + "=" * 70)
    print("BUILDING MODEL")
    print("=" * 70)
    
    model = build_gender_classifier()
    model.summary()
    
    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)
    
    # Callbacks
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint = ModelCheckpoint(
        os.path.join(project_root, f'best_model_{timestamp}.keras'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_accuracy',
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1
    )

    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=LR_SCHEDULER_FACTOR,
    patience=LR_SCHEDULER_PATIENCE,
    min_lr=LR_SCHEDULER_MIN_LR
)
    
    # Training!!
    history = model.fit(
        X_train, y_train,
        validation_data=(X_eval, y_eval),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stop, lr_scheduler],
        verbose=1
    )

    # POST TRAINING EVALUATION + ANALYSIS STUFF
    
    print("\n" + "=" * 70)
    print("EVALUATION ON TEST SET")
    print("=" * 70)
    
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Get predictions for confusion matrix
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives (Female): {cm[0][0]}")
    print(f"  False Positives: {cm[0][1]}")
    print(f"  False Negatives: {cm[1][0]}")
    print(f"  True Positives (Male): {cm[1][1]}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Female', 'Male']))
    
    print(f"\n✓ Best model saved to: {os.path.join(project_root, f'best_model_{timestamp}.keras')}")
    
    # Plot training history
    print("\n" + "=" * 70)
    print("TRAINING HISTORY")
    print("=" * 70)
    
    fig = plt.figure(figsize=(20, 12))
    
    # Training History - Loss
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax1.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Model Loss', fontsize=12, weight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Training History - Accuracy
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax2.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Model Accuracy', fontsize=12, weight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Confusion Matrix
    ax3 = plt.subplot(2, 3, 4)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
                xticklabels=['Female', 'Male'], 
                yticklabels=['Female', 'Male'],
                cbar_kws={'label': 'Count'})
    ax3.set_ylabel('True Label')
    ax3.set_xlabel('Predicted Label')
    ax3.set_title('Confusion Matrix - Test Set', fontsize=12, weight='bold')
    
    # Calculate metrics
    from sklearn.metrics import precision_recall_fscore_support
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(y_test, y_pred)
    
    # Metrics Table
    ax4 = plt.subplot(2, 3, 5)
    ax4.axis('off')
    
    metrics_data = [
        ['Class', 'Precision', 'Recall', 'F1-Score'],
        ['Female', f'{precision_per_class[0]:.4f}', f'{recall_per_class[0]:.4f}', f'{f1_per_class[0]:.4f}'],
        ['Male', f'{precision_per_class[1]:.4f}', f'{recall_per_class[1]:.4f}', f'{f1_per_class[1]:.4f}'],
    ]
    
    table_metrics = ax4.table(cellText=metrics_data, cellLoc='center', loc='center',
                              colWidths=[0.2, 0.25, 0.25, 0.25])
    table_metrics.auto_set_font_size(False)
    table_metrics.set_fontsize(11)
    table_metrics.scale(1, 2.5)
    
    for i in range(4):
        table_metrics[(0, i)].set_facecolor('#40466e')
        table_metrics[(0, i)].set_text_props(weight='bold', color='white')
    
    ax4.set_title('Performance Metrics', fontsize=12, weight='bold', pad=20)
    
    # Network Architecture Table
    ax5 = plt.subplot(2, 3, 6)
    ax5.axis('off')
    
    arch_data = get_model_architecture_data(model)
    
    table_arch = ax5.table(cellText=arch_data, cellLoc='center', loc='center',
                           colWidths=[0.12, 0.18, 0.15, 0.18, 0.15])
    table_arch.auto_set_font_size(False)
    table_arch.set_fontsize(9)
    table_arch.scale(1, 1.8)
    
    for i in range(5):
        table_arch[(0, i)].set_facecolor('#40466e')
        table_arch[(0, i)].set_text_props(weight='bold', color='white')
    
    ax5.set_title('Network Architecture', fontsize=12, weight='bold', pad=20)
    
    plt.suptitle('Training Summary', fontsize=18, weight='bold', y=0.995)
    
    # Add accuracy metrics box
    metrics_text = f'Train Acc: {history.history["accuracy"][-1]:.4f}  |  Val Acc: {history.history["val_accuracy"][-1]:.4f}  |  Test Acc: {test_accuracy:.4f}'
    fig.text(0.5, 0.01, metrics_text, ha='center', fontsize=12, weight='bold',
             bbox=dict(boxstyle='round', facecolor='#e8f4f8', edgecolor='#40466e', linewidth=2, pad=0.8))
    
    plt.tight_layout(rect=[0, 0.04, 1, 0.98])
    plt.savefig(os.path.join(project_root, f'training_summary_{timestamp}.png'), dpi=150, bbox_inches='tight')
    print(f"\n✓ Complete training summary saved to: {os.path.join(project_root, f'training_summary_{timestamp}.png')}")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Final Test Accuracy: {test_accuracy:.4f}")
    print("\nFiles Saved:")
    print(f"  - best_model_{timestamp}.keras")
    print(f"  - training_summary_{timestamp}.png")
    print("=" * 70)


if __name__ == "__main__":
    train_model()
