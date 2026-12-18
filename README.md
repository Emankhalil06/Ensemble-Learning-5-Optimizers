# Ensemble Learning with Five Optimizers

## Project Overview

This project implements an Ensemble Learning approach for multiclass classification using the Dry Bean Dataset.

A Soft Voting Ensemble of five independently initialized Neural Networks is used. Each notebook applies a different optimization algorithm to train the ensemble members.

## Dataset

**Dataset:** Dry Bean Dataset

- Number of classes: 7
- Target column: `Class`
- Task: Multiclass Classification
- Training split: 80%
- Testing split: 20%
- Data preprocessing: Missing-value handling and feature standardization.

## Ensemble Learning Method

The project uses a **Soft Voting Ensemble** consisting of five Neural Network models.

Each model predicts class probabilities, and the final prediction is obtained by averaging the probability outputs of the five models.

### Neural Network Architecture

- Input Layer
- Hidden Layer 1: 64 neurons with ReLU
- Dropout Layer: 0.15
- Hidden Layer 2: 32 neurons with ReLU
- Output Layer: 7 classes

## Optimization Algorithms

Five optimization algorithms are compared:

1. Gradient Descent (GD)
2. Stochastic Gradient Descent (SGD)
3. Mini-Batch Gradient Descent
4. RMSProp
5. Adam

## Project Notebooks

| Notebook | Optimizer |
|---|---|
| 01_Ensemble_GD.ipynb | GD |
| 02_Ensemble_SGD.ipynb | SGD |
| 03_Ensemble_MiniBatch_GD.ipynb | Mini-Batch GD |
| 04_Ensemble_RMSProp.ipynb | RMSProp |
| 05_Ensemble_Adam.ipynb | Adam |

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report
- Confusion Matrix
- Training Loss Curves

## Experimental Results

| Optimizer | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| GD | 68.01% | 73.27% | 68.01% | 60.26% |
| SGD | 92.51% | 92.51% | 92.51% | 92.49% |
| Mini-Batch GD | 92.32% | 92.38% | 92.32% | 92.34% |
| RMSProp | 92.66% | 92.66% | 92.66% | 92.66% |
| Adam | 92.62% | 92.63% | 92.62% | 92.62% |

**Best Accuracy:** RMSProp (92.66%).

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Jupyter Notebook

## How to Run

1. Clone or download this repository.
2. Open the required notebook using Kaggle or Jupyter Notebook.
3. Attach or download the Dry Bean Dataset.
4. Install the required Python libraries.
5. Run all notebook cells.

## Conclusion

The experimental results show that RMSProp achieved the highest accuracy among the five tested optimization algorithms, with 92.66%.

SGD, Mini-Batch GD, and Adam also achieved competitive results, while GD showed lower performance under the tested configuration.

This project demonstrates the use of a Soft Voting Ensemble and compares the effect of different optimization algorithms on its classification performance.
