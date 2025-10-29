# MLP Gender Classification from Speech

[**Read the full report here**](https://gdrl.dev/projects/mlp-gender-classification-from-speech)

A deep learning project that trains a Multi-Layer Perceptron (MLP) to classify speaker gender from voice audio using MFCC features.

## Project Overview

This project provides a complete pipeline for gender classification from voice:

1. **Data Acquisition**: Source and prepare voice datasets
2. **Feature Extraction**: Convert audio to MFCC features using Librosa
3. **Model Architecture**: Build an MLP neural network with TensorFlow/Keras
4. **Training & Evaluation**: Train and evaluate model performance

## Network Architecture

```
Input Layer (13×40 MFCC matrix)
         ↓
Flatten Layer (520 neurons)
         ↓
Dense Layer (256 neurons, ReLU activation)
         ↓
Dropout (0.1)
         ↓
Dense Layer (128 neurons, ReLU activation)
         ↓
Dropout (0.1)
         ↓
Dense Layer (64 neurons, ReLU activation)
         ↓
Dropout (0.1)
         ↓
Output Layer (1 neuron, Sigmoid activation)
         ↓
Binary Classification [0, 1]
```

### Model Configuration

- **Loss Function**: `binary_crossentropy` - Optimised for binary classification
- **Optimizer**: `adam` - Adaptive learning rate optimiser with learning rate of 0.001
- **Metric**: `accuracy` - Percentage of correctly classified samples

**Model Variations**: Initial experiments used different architectures (520 → 128 → 64 → 1) with varying dropout rates to optimise performance and prevent overfitting.

## Installation

1. Clone or download this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset & Workflow

This project uses the [Mozilla Common Voice dataset](https://commonvoice.mozilla.org/en/datasets) (Common Voice Delta Segment 22.0, ~954 MB). 

### Complete Training Pipeline

1. **Download the dataset** from [Common Voice Downloads](https://commonvoice.mozilla.org/en/datasets)
   - Extract the dataset to `datasets/` directory

2. **Create balanced dataset**
```bash
python create_balanced_dataset.py
```
   - Balances male/female samples and creates `balanced_dataset.tsv`

3. **Split into train/eval/test sets**
```bash
python create_train_test_eval.py
```
   - Creates `train_set.tsv`, `eval_set.tsv`, and `test_set.tsv`

4. **Extract MFCC features** and create augmented datasets
```bash
python extract_features.py path/to/train_set.tsv path/to/eval_set.tsv path/to/test_set.tsv
```
   - Generates augmented `.h5` files in `datasets/augmented/`:
     - `train_set.h5`
     - `eval_set.h5`
     - `test_set.h5`

5. **Train the model**
```bash
python train.py
```
   - Trains the neural network on extracted features
   - Outputs trained model as `.keras` file
   - Generates training summary visualisation (PNG)

### Customising the Model

Edit `model.py` to adjust model parameters such as:
- Hidden layer sizes
- Dropout rates
- Learning rate
- Activation functions
- Regularisation techniques

Changes to `model.py` will be reflected when running `train.py`.

## Project Structure

```
mlp-gender-detection-from-speech/
├── model.py              # Neural network model definition
├── requirements.txt      # Project dependencies
├── README.md            # This file
└── data/                # (Create this for audio files)
    ├── male/            # Male voice samples
    └── female/          # Female voice samples
```

## Requirements

- Python 3.8+
- TensorFlow 2.14+
- Librosa 0.10+ (for audio processing)
- NumPy 1.24+ (for numerical operations)
- Scikit-learn 1.3+ (for data splitting)
- Matplotlib 3.8+ (for visualisation)



