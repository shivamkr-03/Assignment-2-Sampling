# Data Sampling Techniques & Model Evaluation

_This is a submission to the [Assignment-2](https://github.com/AnjulaMehto/Sampling_Assignment/tree/main)_

_Submitted by: **Shivam Kumar**, 102303881, 3C63_

## Project Overview

This project demonstrates various **sampling techniques for handling imbalanced datasets** applied to a credit card fraud detection dataset. Since fraud datasets are highly skewed, different imbalance-handling sampling strategies are implemented and evaluated. Five machine learning models are trained on each sampling technique to compare their performance.

---

## Objectives

1. **Understand Data Imbalance**: Identify and visualize the class distribution problem in the credit card dataset.
2. **Balance the Dataset**: Apply imbalance-specific sampling techniques to address skewed class distribution.
3. **Implement Sampling Techniques**: Use 5 different sampling methods to generate balanced training datasets.
4. **Train Multiple Models**: Build and train 5 different classification models.
5. **Compare Performance**: Evaluate model accuracy across all sampling techniques and determine the best combination.

---

## Dataset

- **Source**: Credit Card Fraud Detection Dataset (`Creditcard_data.csv`)
- **Problem**: Highly imbalanced dataset with majority legitimate transactions.
- **Classes**:  
  - Class 0: Legitimate transactions (Majority)  
  - Class 1: Fraudulent transactions (Minority)

Due to severe imbalance, models trained directly on original data may produce misleadingly high accuracy while failing to detect fraud cases properly.

---

## Sampling Techniques Implemented

### 1. **Original Data**
- Baseline model trained on naturally imbalanced dataset.
- Used for comparison with balanced approaches.

### 2. **Random Undersampling**
- Reduces the majority class randomly.
- Balances dataset by removing samples from Class 0.
- Risk: Possible loss of important information.

### 3. **Random Oversampling**
- Duplicates minority class samples.
- Balances dataset by increasing Class 1 samples.
- Risk: May cause overfitting.

### 4. **SMOTE (Synthetic Minority Oversampling Technique)**
- Generates synthetic minority samples.
- Creates new artificial fraud examples.
- More robust than simple oversampling.

### 5. **SMOTETomek**
- Combines SMOTE and Tomek Links.
- Balances dataset and removes borderline noisy samples.

### 6. **NearMiss**
- An undersampling method.
- Selects majority samples closest to minority samples.
- Focuses on difficult classification boundaries.

---

## Machine Learning Models

Five classification models are trained on each sampling technique:

1. **Logistic Regression**
2. **Random Forest**
3. **Support Vector Machine (SVM)**
4. **K-Nearest Neighbors (KNN)**
5. **Decision Tree**

---

## Evaluation Metric

- **Primary Metric**: **Accuracy**
- **Formula**: `(TP + TN) / (TP + TN + FP + FN)`

> Note: For imbalanced datasets, accuracy alone can be misleading. Metrics such as Precision, Recall, and F1-score are more suitable for fraud detection problems. However, accuracy is used here as per assignment instructions.

---

## How to Use

### Prerequisites

```bash
pip install pandas numpy scikit-learn imbalanced-learn
```

### Running the Notebook

1. Open `sampling_assignment.ipynb` in Jupyter Notebook or Google Colab.
2. Run cells sequentially.
3. The final accuracy comparison table will be generated.
4. Results are saved as `Sampling_Results.csv`.

---

## Results Summary

The results are stored in `Sampling_Results.csv`.

| Model | Original Data | Random Under | Random Over | SMOTE | SMOTETomek | NearMiss |
|--------|-------------|--------------|-------------|-------|------------|-----------|
| Logistic Regression | 0.9828 | 0.6250 | 0.9267 | 0.9310 | 0.9310 | 0.7586 |
| Decision Tree | 0.9655 | 0.8319 | 0.9526 | 0.9569 | 0.9526 | 0.4828 |
| Random Forest | 0.9871 | 0.4569 | 0.9871 | 0.9871 | 0.9871 | 0.5000 |
| KNN | 0.9871 | 0.6078 | 0.9784 | 0.7026 | 0.6853 | 0.1940 |
| SVM | 0.9871 | 0.6552 | 0.7155 | 0.5000 | 0.4655 | 0.4009 |

---

## Conclusion

- Random Forest consistently performed best across most sampling techniques.
- Random Oversampling and SMOTE produced strong results.
- Random Undersampling and NearMiss significantly reduced accuracy due to loss of information.
- Sampling techniques designed specifically for imbalanced datasets (SMOTE-based methods) are more effective for fraud detection tasks.

This project demonstrates how proper sampling strategy selection significantly impacts machine learning model performance on imbalanced datasets.
