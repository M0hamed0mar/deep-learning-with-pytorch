<p align="center">
  <img src="assets/playlist-cover.png" alt="Deep Learning with PyTorch - Code 2 AI" width="100%">
</p>

# Deep Learning with PyTorch

A complete, hands-on course that takes you from the core ideas of deep learning to training, evaluating, saving and deploying neural networks with PyTorch on real-style tabular problems. The video lessons are in Arabic. All notebooks, code comments and datasets are in English.

[![YouTube](https://img.shields.io/badge/YouTube-Watch%20the%20playlist-red?logo=youtube&logoColor=white)](https://www.youtube.com/playlist?list=PLTTKPGxm2Xp0)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Mohamed%20Omar-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mohamed-omar-eng/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)

---

## Table of Contents

1. [About the Course](#about-the-course)
2. [Who This Course Is For](#who-this-course-is-for)
3. [Prerequisites](#prerequisites)
4. [What You Will Learn](#what-you-will-learn)
5. [Course Content](#course-content)
6. [Repository Structure](#repository-structure)
7. [The Practical Notebooks](#the-practical-notebooks)
8. [Datasets](#datasets)
9. [How to Run the Notebooks](#how-to-run-the-notebooks)
10. [About the Instructor](#about-the-instructor)
11. [License](#license)

---

## About the Course

This course is divided into two parts.

**Part 1: Theory (videos 01 to 13).** You learn what deep learning is and why it works: the perceptron, artificial neural networks, loss functions, optimization algorithms, backpropagation, activation functions, and the techniques that make training more stable and accurate. Every idea is built step by step, starting from the problem it solves.

**Part 2: Practice with PyTorch (videos 14 to 24).** You apply the theory in code. You start with PyTorch fundamentals (tensors, autograd and the training loop), then you build complete projects, one for each major type of prediction problem: regression, binary classification, multi-class classification and multi-label classification. The last project shows how to save a trained model and use it in a different environment.

Each practical project follows the same professional workflow, so you learn a method you can reuse:

```
Problem  ->  Exploratory Data Analysis  ->  Preprocessing  ->  Dataset and DataLoader
   ->  Model  ->  Training  ->  Evaluation  ->  Save and Load
```

## Who This Course Is For

- Students and graduates who want to move from classical machine learning to deep learning.
- Software engineers and data analysts who want to start with PyTorch.
- Anyone who prefers to learn deep learning in Arabic with complete, runnable code.

## Prerequisites

| Level | Requirement |
|-------|-------------|
| Required | Python fundamentals: variables, functions, loops, lists and dictionaries |
| Helpful | Basic pandas and NumPy |
| Helpful | Basic machine learning ideas: features and labels, train and test sets, overfitting |

You do not need prior experience with deep learning or PyTorch. You do not need advanced mathematics: the course explains each concept it uses.

## What You Will Learn

- The foundations of deep learning: the perceptron, neural networks, loss functions, gradient descent, Adam and backpropagation.
- How activation functions, regularization and learning-rate scheduling affect training.
- PyTorch fundamentals: tensors, autograd, `nn.Module`, `Dataset` and `DataLoader`, and the training and validation loop.
- A full tabular workflow: exploring data, encoding categorical features, feature scaling and splitting data correctly.
- Choosing the output layer and loss function for each problem type: regression, binary, multi-class and multi-label.
- Handling imbalanced data with SMOTE, class weights and `pos_weight`.
- Evaluating models with the right metrics, including R2, RMSE, MAE, precision, recall, F1, confusion matrices, Hamming loss and exact match.
- Detecting and reducing overfitting with dropout, weight decay and early stopping.
- Tuning decision thresholds, and using one threshold per label.
- Saving a trained model together with its scaler, and using both in a new environment with the same preprocessing.

## Course Content

### Part 1: Theory

| Video | Topic |
|-------|-------|
| 01 | Course Introduction and Roadmap |
| 02 | What is Deep Learning |
| 03 | Deep Learning Applications |
| 04 | Google Colab Setup and Overview |
| 05 | Linear Regression Review: Foundations for the Perceptron |
| 06 | The Perceptron (Neuron) Explained |
| 07 | Artificial Neural Networks (ANN) |
| 08 | Loss and Cost Functions |
| 09 | Optimization Algorithms: Gradient Descent to Adam |
| 10 | Backpropagation Step by Step |
| 11 | Activation Functions |
| 12 | Improving Neural Network Training |
| 13 | Deep Learning Frameworks |

### Part 2: Practice with PyTorch

| Video | Topic | Notebook |
|-------|-------|----------|
| 14 | Your First Steps in PyTorch: Understanding Tensors | 01 PyTorch Basics |
| 15 | How PyTorch Learns: Autograd and the Training Loop | 01 PyTorch Basics |
| 16 | Build Your First Neural Network in PyTorch | 01 PyTorch Basics |
| 17 | House Price Prediction: EDA and Data Preprocessing | 02 Regression |
| 18 | House Price Prediction: Model Training and Evaluation | 02 Regression |
| 19 | Customer Churn Prediction: EDA, Preprocessing and SMOTE | 03 Binary Classification |
| 20 | Customer Churn Prediction: Model Training and Evaluation | 03 Binary Classification |
| 21 | Multi-Class Classification: Data and Softmax | 04 Multi-Class Classification |
| 22 | Multi-Class Classification: Training and Evaluation | 04 Multi-Class Classification |
| 23 | Multi-Label Classification | 05 Multi-Label Classification |
| 24 | Model Deployment | 06 and 07 Deployment |

## Repository Structure

```
deep-learning-with-pytorch/
|-- notebooks/
|   |-- 01_PyTorch_Basics.ipynb
|   |-- 02_Regression_Housing_Prices.ipynb
|   |-- 03_Binary_Classification_Churn.ipynb
|   |-- 04_Multi_Class_Student_Performance.ipynb
|   |-- 05_Multi_Label_Telecom_Services.ipynb
|   `-- 06_Deployment/
|       |-- 06_Regression_Model_for_Deployment.ipynb
|       |-- 07_Model_Deployment.ipynb
|       |-- housing_prices_regression.csv
|       |-- house_price_model.pth
|       `-- scaler.pkl
|-- datasets/
|   |-- housing_prices_regression.csv
|   |-- subscription_churn_binary.csv
|   |-- student_performance_multiclass.csv
|   `-- telecom_services_multilabel.csv
|-- assets/
|-- requirements.txt
|-- LICENSE
`-- README.md
```

The `06_Deployment` folder is self-contained: it holds the two deployment notebooks together with the trained model, the fitted scaler and the data they use, so you can upload the whole folder to a new environment and run notebook 07 without training anything.

## The Practical Notebooks

| Notebook | Problem type | Dataset | Main topics | Open |
|----------|--------------|---------|-------------|------|
| 01 PyTorch Basics | Foundations | Built inside the notebook | Tensors, autograd, `nn.Module`, `DataLoader`, training and validation loop, save and load | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M0hamed0mar/deep-learning-with-pytorch/blob/main/notebooks/01_PyTorch_Basics.ipynb) |
| 02 Regression | Regression: predict a house price | `housing_prices_regression.csv` | EDA, ordinal and one-hot encoding, scaling, train, validation and test split, linear regression baseline, neural network, overfitting | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M0hamed0mar/deep-learning-with-pytorch/blob/main/notebooks/02_Regression_Housing_Prices.ipynb) |
| 03 Binary Classification | Binary: will a customer churn | `subscription_churn_binary.csv` | Imbalanced data, SMOTE, `BCEWithLogitsLoss`, learning-rate scheduler, early stopping, threshold tuning | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M0hamed0mar/deep-learning-with-pytorch/blob/main/notebooks/03_Binary_Classification_Churn.ipynb) |
| 04 Multi-Class Classification | Multi-class: student performance level | `student_performance_multiclass.csv` | Softmax, `CrossEntropyLoss`, class weights, confusion matrix, comparing optimizers | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M0hamed0mar/deep-learning-with-pytorch/blob/main/notebooks/04_Multi_Class_Student_Performance.ipynb) |
| 05 Multi-Label Classification | Multi-label: which services a customer uses | `telecom_services_multilabel.csv` | Sigmoid on several outputs, `pos_weight`, Hamming loss, exact match, micro and macro F1, one threshold per label | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M0hamed0mar/deep-learning-with-pytorch/blob/main/notebooks/05_Multi_Label_Telecom_Services.ipynb) |
| 06 Train and Save | Regression | `housing_prices_regression.csv` | Quick preprocessing, training, saving the model weights and the scaler | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M0hamed0mar/deep-learning-with-pytorch/blob/main/notebooks/06_Deployment/06_Regression_Model_for_Deployment.ipynb) |
| 07 Model Deployment | Deployment | `housing_prices_regression.csv` | Loading the saved model and scaler, a preprocessing function, a prediction function, checking the results | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M0hamed0mar/deep-learning-with-pytorch/blob/main/notebooks/06_Deployment/07_Model_Deployment.ipynb) |

## Datasets

All datasets are **synthetic**: they were generated with Python code for teaching. They are not real customer, student or property data. They are designed to behave like real tabular data (mixed numeric and categorical features, class imbalance, noise), so the techniques in the course apply directly to real projects.

| File | Task | Target |
|------|------|--------|
| `housing_prices_regression.csv` | Regression | `price_egp` |
| `subscription_churn_binary.csv` | Binary classification | churn indicator |
| `student_performance_multiclass.csv` | Multi-class classification | performance level (4 classes) |
| `telecom_services_multilabel.csv` | Multi-label classification | 5 service columns that start with `svc_` |

## How to Run the Notebooks

### Option 1: Google Colab (recommended)

No installation is needed, and every library used in the course is already available in Colab. The one exception is `imbalanced-learn` (used for SMOTE in notebook 03): if Colab reports that it is missing, run `!pip install imbalanced-learn` in a cell.

1. Click the **Open in Colab** badge of the notebook.
2. Download the dataset of the notebook from the `datasets` folder of this repository.
3. In Colab, open the **Files** panel, upload the dataset, and make sure the path in the `pd.read_csv(...)` cell matches the uploaded file.
4. Run the cells from top to bottom.

For notebooks 06 and 07, upload the files that each notebook asks for at the top, then run them in order. Notebook 06 creates `house_price_model.pth` and `scaler.pkl`, and notebook 07 loads them.

### Option 2: Run locally

```bash
git clone https://github.com/M0hamed0mar/deep-learning-with-pytorch.git
cd deep-learning-with-pytorch

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

When you run locally, change the path in the `pd.read_csv(...)` cell from `/content/...` to the local path, for example `../datasets/housing_prices_regression.csv`.

## About the Instructor

**Mohamed Omar** is an AI Engineer who builds LLM-based systems and teaches AI engineering. This course is part of the **Code 2 AI** channel.

- YouTube: [Deep Learning with PyTorch playlist](https://www.youtube.com/playlist?list=PLTTKPGxm2Xp0)
- LinkedIn: [mohamed-omar-eng](https://www.linkedin.com/in/mohamed-omar-eng/)
- GitHub: [M0hamed0mar](https://github.com/M0hamed0mar)

If the course helps you, please star the repository and share the playlist.

## License

The code and datasets in this repository are released under the [MIT License](LICENSE).
