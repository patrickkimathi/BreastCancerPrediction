{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 28,
   "id": "565f9c3e-5623-43d2-b5dd-4e1a1f600fe8",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "'\\nPatrick Kariuki\\nPower Learn Project Africa\\nTask 3: Predictive Analytics for Resource Allocation\\nDataset: Use Kaggle Breast Cancer Dataset.\\nGoal:\\nPreprocess data (clean, label, split).\\nTrain a model (e.g., Random Forest) to predict issue priority (high/medium/low).\\nEvaluate using accuracy and F1-score.\\nDeliverable: Jupyter Notebook + performance metrics.\\n'"
      ]
     },
     "execution_count": 28,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "\"\"\"\n",
    "Patrick Kariuki\n",
    "Power Learn Project Africa\n",
    "Task 3: Predictive Analytics for Resource Allocation\n",
    "Dataset: Use Kaggle Breast Cancer Dataset.\n",
    "Goal:\n",
    "Preprocess data (clean, label, split).\n",
    "Train a model (e.g., Random Forest) to predict issue priority (high/medium/low).\n",
    "Evaluate using accuracy and F1-score.\n",
    "Deliverable: Jupyter Notebook + performance metrics.\n",
    "\"\"\""
   ]
  },
  {
   "cell_type": "markdown",
   "id": "310933ac-8d3a-4ad7-bf86-1237ed63a9c2",
   "metadata": {},
   "source": [
    "Import Libraries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "6bd95a38-a50f-4d14-9577-5365e0c7f156",
   "metadata": {},
   "outputs": [],
   "source": [
    "#Import relevant Libraries\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import seaborn as sns\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "#from scikit-learn \n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import LabelEncoder\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.metrics import accuracy_score, f1_score, classification_report\n",
    "from sklearn.impute import SimpleImputer\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "6ceaf036-0306-4270-ada0-fdc8811c6ee9",
   "metadata": {},
   "source": [
    "DATA SET LOADING "
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 17,
   "id": "308c318f-17b7-42b0-b5e9-32974c964b0d",
   "metadata": {},
   "outputs": [],
   "source": [
    "#laod the data set\n",
    "brstcancer_df = pd.read_csv(r\"D:\\DATA ANALYTICS\\Breast_cancer_data.csv\")  \n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "fabfc245-b26d-47d7-97ca-35729e5fd858",
   "metadata": {},
   "source": [
    "Data set Discovery and Exploration"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 16,
   "id": "7ce0aae8-edba-49e7-b5e0-48217413b8ed",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>mean_radius</th>\n",
       "      <th>mean_texture</th>\n",
       "      <th>mean_perimeter</th>\n",
       "      <th>mean_area</th>\n",
       "      <th>mean_smoothness</th>\n",
       "      <th>diagnosis</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>17.99</td>\n",
       "      <td>10.38</td>\n",
       "      <td>122.80</td>\n",
       "      <td>1001.0</td>\n",
       "      <td>0.11840</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>20.57</td>\n",
       "      <td>17.77</td>\n",
       "      <td>132.90</td>\n",
       "      <td>1326.0</td>\n",
       "      <td>0.08474</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>19.69</td>\n",
       "      <td>21.25</td>\n",
       "      <td>130.00</td>\n",
       "      <td>1203.0</td>\n",
       "      <td>0.10960</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>11.42</td>\n",
       "      <td>20.38</td>\n",
       "      <td>77.58</td>\n",
       "      <td>386.1</td>\n",
       "      <td>0.14250</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>20.29</td>\n",
       "      <td>14.34</td>\n",
       "      <td>135.10</td>\n",
       "      <td>1297.0</td>\n",
       "      <td>0.10030</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "   mean_radius  mean_texture  mean_perimeter  mean_area  mean_smoothness  \\\n",
       "0        17.99         10.38          122.80     1001.0          0.11840   \n",
       "1        20.57         17.77          132.90     1326.0          0.08474   \n",
       "2        19.69         21.25          130.00     1203.0          0.10960   \n",
       "3        11.42         20.38           77.58      386.1          0.14250   \n",
       "4        20.29         14.34          135.10     1297.0          0.10030   \n",
       "\n",
       "   diagnosis  \n",
       "0          0  \n",
       "1          0  \n",
       "2          0  \n",
       "3          0  \n",
       "4          0  "
      ]
     },
     "execution_count": 16,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "#display the first 5 rows \n",
    "brstcancer_df.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 18,
   "id": "2f8abb14-f03d-4b50-8d41-1a7ea1b0a7a4",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "(569, 6)"
      ]
     },
     "execution_count": 18,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "#check the number of rows and columns\n",
    "brstcancer_df.shape"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 19,
   "id": "ca9867c0-d0b5-4556-8b11-e46ed5f387ac",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "mean_radius        float64\n",
       "mean_texture       float64\n",
       "mean_perimeter     float64\n",
       "mean_area          float64\n",
       "mean_smoothness    float64\n",
       "diagnosis            int64\n",
       "dtype: object"
      ]
     },
     "execution_count": 19,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "#check the data types \n",
    "brstcancer_df.dtypes"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 20,
   "id": "82f00a9b-c63c-4cb7-ad97-4a0e963e5b26",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>mean_radius</th>\n",
       "      <th>mean_texture</th>\n",
       "      <th>mean_perimeter</th>\n",
       "      <th>mean_area</th>\n",
       "      <th>mean_smoothness</th>\n",
       "      <th>diagnosis</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>count</th>\n",
       "      <td>569.000000</td>\n",
       "      <td>569.000000</td>\n",
       "      <td>569.000000</td>\n",
       "      <td>569.000000</td>\n",
       "      <td>569.000000</td>\n",
       "      <td>569.000000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>mean</th>\n",
       "      <td>14.127292</td>\n",
       "      <td>19.289649</td>\n",
       "      <td>91.969033</td>\n",
       "      <td>654.889104</td>\n",
       "      <td>0.096360</td>\n",
       "      <td>0.627417</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>std</th>\n",
       "      <td>3.524049</td>\n",
       "      <td>4.301036</td>\n",
       "      <td>24.298981</td>\n",
       "      <td>351.914129</td>\n",
       "      <td>0.014064</td>\n",
       "      <td>0.483918</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>min</th>\n",
       "      <td>6.981000</td>\n",
       "      <td>9.710000</td>\n",
       "      <td>43.790000</td>\n",
       "      <td>143.500000</td>\n",
       "      <td>0.052630</td>\n",
       "      <td>0.000000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>25%</th>\n",
       "      <td>11.700000</td>\n",
       "      <td>16.170000</td>\n",
       "      <td>75.170000</td>\n",
       "      <td>420.300000</td>\n",
       "      <td>0.086370</td>\n",
       "      <td>0.000000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>50%</th>\n",
       "      <td>13.370000</td>\n",
       "      <td>18.840000</td>\n",
       "      <td>86.240000</td>\n",
       "      <td>551.100000</td>\n",
       "      <td>0.095870</td>\n",
       "      <td>1.000000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>75%</th>\n",
       "      <td>15.780000</td>\n",
       "      <td>21.800000</td>\n",
       "      <td>104.100000</td>\n",
       "      <td>782.700000</td>\n",
       "      <td>0.105300</td>\n",
       "      <td>1.000000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>max</th>\n",
       "      <td>28.110000</td>\n",
       "      <td>39.280000</td>\n",
       "      <td>188.500000</td>\n",
       "      <td>2501.000000</td>\n",
       "      <td>0.163400</td>\n",
       "      <td>1.000000</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "       mean_radius  mean_texture  mean_perimeter    mean_area  \\\n",
       "count   569.000000    569.000000      569.000000   569.000000   \n",
       "mean     14.127292     19.289649       91.969033   654.889104   \n",
       "std       3.524049      4.301036       24.298981   351.914129   \n",
       "min       6.981000      9.710000       43.790000   143.500000   \n",
       "25%      11.700000     16.170000       75.170000   420.300000   \n",
       "50%      13.370000     18.840000       86.240000   551.100000   \n",
       "75%      15.780000     21.800000      104.100000   782.700000   \n",
       "max      28.110000     39.280000      188.500000  2501.000000   \n",
       "\n",
       "       mean_smoothness   diagnosis  \n",
       "count       569.000000  569.000000  \n",
       "mean          0.096360    0.627417  \n",
       "std           0.014064    0.483918  \n",
       "min           0.052630    0.000000  \n",
       "25%           0.086370    0.000000  \n",
       "50%           0.095870    1.000000  \n",
       "75%           0.105300    1.000000  \n",
       "max           0.163400    1.000000  "
      ]
     },
     "execution_count": 20,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "#display the summary statistics\n",
    "brstcancer_df.describe()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "34aa6035-7273-4170-836c-282282e69381",
   "metadata": {},
   "source": [
    "Basic Data Cleaning"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "35a4bdef-d818-4ffa-8da7-deee9c00cfe0",
   "metadata": {
    "scrolled": true
   },
   "outputs": [
    {
     "data": {
      "text/plain": [
       "mean_radius        0\n",
       "mean_texture       0\n",
       "mean_perimeter     0\n",
       "mean_area          0\n",
       "mean_smoothness    0\n",
       "diagnosis          0\n",
       "dtype: int64"
      ]
     },
     "execution_count": 3,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "#Check and handle the missing values\n",
    "brstcancer_df.isnull().sum()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "56328492-f233-42e9-93f7-e96ae2b32367",
   "metadata": {
    "scrolled": true
   },
   "source": [
    " Create Priority Target Variable"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 21,
   "id": "ae6899ef-a7ef-400d-8737-37eed808739d",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Based on tumor radius\n",
    "radius = brstcancer_df[\"mean_radius\"]\n",
    "\n",
    "conditions = [\n",
    "    (radius > radius.quantile(0.67)),   # highest risk\n",
    "    (radius > radius.quantile(0.33)) & (radius <= radius.quantile(0.67)),\n",
    "    (radius <= radius.quantile(0.33))\n",
    "]\n",
    "\n",
    "priorities = [\"High\", \"Medium\", \"Low\"]"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 22,
   "id": "174f0839-4920-4dc7-ac81-31da35ad913c",
   "metadata": {},
   "outputs": [],
   "source": [
    "#select the conditions and priorities\n",
    "brstcancer_df[\"priority\"] = np.select(conditions, priorities)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "58a28ce1-07c4-46a1-85c6-147664d4577e",
   "metadata": {},
   "source": [
    "Perform Encoding for Priority"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 23,
   "id": "13c7dd46-bba2-41cc-b80d-d98a1e931601",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "0      0\n",
      "1      0\n",
      "2      0\n",
      "3      1\n",
      "4      0\n",
      "      ..\n",
      "564    0\n",
      "565    0\n",
      "566    0\n",
      "567    0\n",
      "568    1\n",
      "Name: priority_label, Length: 569, dtype: int32\n"
     ]
    }
   ],
   "source": [
    "# Encode priority for model training\n",
    "le = LabelEncoder()\n",
    "brstcancer_df[\"priority_label\"] = le.fit_transform(brstcancer_df[\"priority\"])\n",
    "print(brstcancer_df[\"priority_label\"])"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "76c2006f-7924-4742-a16a-33c268eea155",
   "metadata": {},
   "source": [
    "Split Data"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 24,
   "id": "01c24e14-8269-474b-b78e-3c17e25b0c28",
   "metadata": {},
   "outputs": [],
   "source": [
    "#split the data set into  train set and test set\n",
    "X = brstcancer_df.drop([\"priority\", \"priority_label\"], axis=1)\n",
    "y = brstcancer_df[\"priority_label\"]"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "300692c7-a4fc-4da6-9cda-8c042b7dbec2",
   "metadata": {},
   "source": [
    "Train Random Forest Model\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 25,
   "id": "2cb3b4a0-cd80-41ae-b48e-72310eec2015",
   "metadata": {},
   "outputs": [],
   "source": [
    "#Set the test and train sizes and the random_state  for reproducibility\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.2, random_state=42, stratify=y\n",
    ")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "707dc645-ec19-44ee-b79f-47dfcb245c20",
   "metadata": {},
   "outputs": [],
   "source": [
    "rf = RandomForestClassifier(\n",
    "    n_estimators=200,\n",
    "    max_depth=10,\n",
    "    random_state=42\n",
    ")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "de90d86e-448c-42f8-ae9a-5e42019826c6",
   "metadata": {},
   "source": [
    "Fit/Predict  the the model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 26,
   "id": "ddee228e-1e32-4d53-a68d-97f3d6c14ab9",
   "metadata": {},
   "outputs": [],
   "source": [
    "#predict \n",
    "rf.fit(X_train, y_train)\n",
    "y_pred = rf.predict(X_test)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "b2db600c-f48c-438a-aeb7-711ae0c64fbd",
   "metadata": {},
   "source": [
    "Model Evaluation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "0e024fc2-3b9a-4f7c-a6fc-0ae7144a9b42",
   "metadata": {},
   "outputs": [],
   "source": [
    "#Evaluation Metrics\n",
    "accuracy = accuracy_score(y_test, y_pred)\n",
    "f1 = f1_score(y_test, y_pred, average='weighted')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "1e1ae165-c837-4580-9c3d-a994108591cc",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Model Performance\n",
      "----------------------------\n",
      "Accuracy: 0.9912\n",
      "F1-Score (weighted): 0.9912\n",
      "\n",
      "Classification Report\n",
      "              precision    recall  f1-score   support\n",
      "\n",
      "           0       1.00      1.00      1.00        38\n",
      "           1       0.97      1.00      0.99        37\n",
      "           2       1.00      0.97      0.99        39\n",
      "\n",
      "    accuracy                           0.99       114\n",
      "   macro avg       0.99      0.99      0.99       114\n",
      "weighted avg       0.99      0.99      0.99       114\n",
      "\n"
     ]
    }
   ],
   "source": [
    "#Printhe evaluation metrics results\n",
    "print(\"Model Performance\")\n",
    "print(\"----------------------------\")\n",
    "print(f\"Accuracy: {accuracy:.4f}\")\n",
    "print(f\"F1-Score (weighted): {f1:.4f}\\n\")\n",
    "\n",
    "print(\"Classification Report\")\n",
    "print(classification_report(y_test, y_pred))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "0ee20a20-34b5-4836-b909-144d6cae7a2c",
   "metadata": {},
   "source": [
    "Strong Macro and Weighted Averages\n",
    "Macro average = 0.99\n",
    "Weighted average = 0.99\n",
    "This shows the model performs uniformly well across all classes, even if they have different frequencies."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 13,
   "id": "7343d03f-eabd-4162-973f-33a57a471414",
   "metadata": {},
   "outputs": [],
   "source": [
    "## Confusion Matrix"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 14,
   "id": "d2e11c2c-9c84-4547-a2ac-0f23187fba23",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 600x400 with 2 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "#Plot the Confusion Matrix\n",
    "plt.figure(figsize=(6,4))\n",
    "sns.heatmap( pd.crosstab(y_test, y_pred),\n",
    "            annot=True, fmt='d', cmap='Blues'\n",
    "           )\n",
    "plt.title(\"Confusion Matrix\")\n",
    "plt.xlabel(\"Predicted\")\n",
    "plt.ylabel(\"Actual\")\n",
    "plt.show()\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "c13672bd-5f26-42af-b519-3235bd1fac35",
   "metadata": {},
   "source": [
    "The confusion matrix visually confirms the impressive performance:\n",
    "\n",
    "1. Nearly Perfect Diagonal Pattern\n",
    "\n",
    "Most predictions lie along the diagonal (38, 37, 38), meaning:\n",
    "\n",
    "Class 0 → 38 correct predictions\n",
    "\n",
    "Class 1 → 37 correct predictions\n",
    "\n",
    "Class 2 → 38 correct predictions"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "6877b284-db9e-40ed-b6c3-b3a9035b57cd",
   "metadata": {},
   "source": [
    "Overall Interpretation\n",
    "\n",
    "The Random Forest classifier performs extremely well on the breast cancer dataset, achieving almost perfect accuracy and class-level performance. Both the classification report and confusion matrix show that the model:\n",
    "\n",
    "Identifies all classes accurately\n",
    "\n",
    "Makes very few mistakes\n",
    "\n",
    "Maintains balanced performance across categories\n",
    "\n",
    "Handles multi-class prediction without bias\n",
    "\n",
    "Is suitable for high-stake medical-like decision tasks\n",
    "\n",
    "This indicates the model is highly dependable and suitable for deployment, assuming ethical and fairness considerations are addressed (as covered in your earlier section)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "ec393c45-5521-4e6e-b67c-a430a0ecff5b",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.7"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
