# Breast Cancer Classification -- Random Forest Model

This project developed a predictive model using the Kaggle Breast Cancer
dataset to classify cases into three priority levels, based on tumor
characteristics. After preprocessing, handling missing data, and
encoding categorical values, a Random Forest classifier was trained and
evaluated on the processed dataset.

## Model Performance Overview

The Random Forest classifier demonstrated exceptionally high
performance, achieving: - **Accuracy:** 0.9912\
- **Weighted F1-score:** 0.9912

These metrics indicate that the model is highly effective at learning
complex patterns and distinguishing between the three priority classes
with almost perfect precision and recall.

## Key Findings from the Classification Report

The classification report reveals consistently strong results across all
three classes:

-   **Precision (0.97 -- 1.00):** The model rarely produces false
    positives.
-   **Recall (0.97 -- 1.00):** The model almost never misses true cases.
-   **F1-score (0.98 -- 1.00):** Confirms the model's reliability in all
    classes.

Both the **macro average** and **weighted average** F1-scores are 0.99,
demonstrating robust performance across classes.

## Insights from the Confusion Matrix

The confusion matrix confirms the model's accuracy:

-   Nearly all predictions lie along the diagonal (correct
    classifications).
-   Only **one misclassification** occurred.
-   No bias toward any specific class.

## Overall Interpretation

The Random Forest model has proven to be highly accurate, balanced, and
dependable. With excellent precision, recall, and F1-scores, it is
suitable for deployment in real-world environments, assuming ongoing
fairness monitoring and ethical considerations.

This project highlights: - The effectiveness of ensemble models in
multi-class classification\
- The importance of thorough evaluation using accuracy, F1-score, and
confusion matrices\
- The role of ethical reflection in responsible AI deployments
