# EMG Signal Classification Using a Convolutional Neural Network

A machine learning project that uses a Convolutional Neural Network (CNN) to classify Electromyography (EMG) signals into four different classes.

The project was developed in Python using TensorFlow/Keras and explores how neural networks can be applied to EMG signal classification.

## Overview

The dataset consists of EMG signal samples collected from an 8×8 sensor configuration. Each sample contains 64 input values (8 time steps × 8 sensors) and a corresponding class label.

The goal is to train a neural network that learns patterns in the input signals and predicts the corresponding class.

## Model Architecture

The project uses a CNN implemented with Keras Sequential API.

The architecture consists of:

1. **Input Layer** – Accepts an 8×8 single-channel input.
2. **Convolutional Layer** – 32 filters with a 3×3 kernel and ReLU activation.
3. **Batch Normalization** – Normalizes intermediate activations.
4. **Max Pooling** – Reduces spatial dimensions from 8×8 to 4×4.
5. **Convolutional Layer** – 64 filters with a 3×3 kernel and ReLU activation.
6. **Batch Normalization** – Applied after the second convolutional layer.
7. **Flatten Layer** – Converts feature maps into a one-dimensional vector.
8. **Dense Layer** – 64 neurons with ReLU activation.
9. **Dropout** – Dropout rate of 0.3 to help reduce overfitting.
10. **Output Layer** – 4 neurons with Softmax activation, representing the four possible classes.

## Data Preprocessing

The preprocessing pipeline includes:

- Loading four CSV datasets, one for each class.
- Combining the datasets into a single dataset.
- Randomly shuffling the samples.
- Splitting the data into training (80%) and testing (20%) sets using stratified sampling.
- Standardizing the input features using `StandardScaler`.
- Reshaping the input data into `(8, 8, 1)` to match the CNN input shape.

The scaler is fitted on the training data and then applied to the test data to avoid data leakage.

## Model Evaluation

The project includes functionality for evaluating model performance using several classification metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC (One-vs-Rest)

The implementation also includes visualization utilities for inspecting EMG signals and comparing predicted classes with their actual labels.

## Technologies & Libraries

- **Python**
- **TensorFlow / Keras** – Neural network implementation and inference.
- **NumPy** – Numerical operations and data manipulation.
- **Pandas** – Dataset loading and processing.
- **Scikit-learn** – Data preprocessing, train/test splitting, and evaluation metrics.
- **Matplotlib** – Data visualization.

## Repository Structure

```text
neuralNetworkEMGSignals/
│
├── emgSignaliKlasa0.csv
├── emgSignaliKlasa1.csv
├── emgSignaliKlasa2.csv
├── emgSignaliKlasa3.csv
│
├── model.keras
├── nm.py
│
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

Clone the repository:

```bash
git clone https://github.com/mayer12-dot/neuralNetworkEMGSignals.git
cd neuralNetworkEMGSignals
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
```

### Running the Project

Make sure the CSV datasets and the trained model (`model.keras`) are located in the project directory.

Run the Python script:

```bash
python nm.py
```

The script loads the saved model, processes the EMG dataset, and performs predictions on the test set.

## Project Goals

This project was developed to gain practical experience in:

- Applying deep learning to signal classification.
- Designing and implementing CNN architectures.
- Working with multidimensional sensor data.
- Data preprocessing and normalization.
- Evaluating machine learning models using classification metrics.
- Understanding how neural networks can extract meaningful patterns from EMG signals.

## Future Improvements

- Experimenting with different CNN architectures and hyperparameters.
- Comparing CNN performance with other machine learning approaches.
- Exploring signal filtering and additional preprocessing techniques.
- Improving model evaluation and visualization.
- Investigating real-time EMG signal classification.
