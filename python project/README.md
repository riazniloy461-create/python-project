# Bank Marketing Campaign Response Prediction Using Machine Learning

## Project Overview

This project develops a machine-learning classification system to predict whether a bank customer will subscribe to a term deposit after a direct marketing campaign.

The workflow covers data provenance, data auditing, exploratory analysis, leakage-aware preprocessing, baseline modelling, candidate-model comparison, hyperparameter tuning, final evaluation, error analysis, interpretation, and reproducibility.

---

## Problem Statement

The objective is to predict the target variable `y`:

- `0` = No subscription
- `1` = Subscription

Because the target is imbalanced, model evaluation emphasizes precision, recall, F1-score, ROC-AUC, and the confusion matrix rather than accuracy alone.

---

## Dataset

### Source

UCI Machine Learning Repository — Bank Marketing Dataset

https://archive.ics.uci.edu/dataset/222/bank+marketing

The UCI dataset describes direct marketing campaigns of a Portuguese banking institution conducted using phone calls.

The dataset contains **45,211 records and 17 columns in the project CSV**: 16 input features plus the target variable `y`.

### Raw Data

The unchanged raw dataset is stored at:

```text
Data/Raw/bank-full.csv
```

The accompanying source-information file is:

```text
Data/Raw/bank-names.txt
```

### License and Permission

The Bank Marketing Dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license. The license permits the sharing and adaptation of the dataset for any purpose, provided that appropriate credit is given.

Appropriate attribution is provided in this project through the UCI source citation and the original publication reference.

---

## Dataset Variables

| Variable | Type | Unit / Values | Description |
|---|---|---|---|
| `age` | Numerical | Years | Age of the customer |
| `job` | Categorical | Category | Type of job |
| `marital` | Categorical | Category | Marital status |
| `education` | Categorical | Category | Education level |
| `default` | Categorical | yes/no | Credit in default |
| `balance` | Numerical | Dataset currency unit | Average yearly balance |
| `housing` | Categorical | yes/no | Housing loan |
| `loan` | Categorical | yes/no | Personal loan |
| `contact` | Categorical | Category | Communication contact type |
| `day` | Numerical | Day of month | Last contact day |
| `month` | Categorical | Month | Last contact month |
| `duration` | Numerical | Seconds | Duration of the last contact |
| `campaign` | Numerical | Count | Contacts during the campaign |
| `pdays` | Numerical | Days / -1 sentinel | Days since previous contact |
| `previous` | Numerical | Count | Contacts before this campaign |
| `poutcome` | Categorical | Category | Previous campaign outcome |
| `y` | Binary target | 0/1 | Term-deposit subscription |

Target encoding:

```text
No  -> 0
Yes -> 1
```

---

## Data Audit and Preparation

The dataset was audited for:

- Missing values
- Duplicate records
- Data types
- Unique/category values
- Negative and special values
- Outlier/distribution patterns
- Target-class distribution

Audit findings:

- Shape: `45,211 × 17`
- Missing values: none found in the audited dataset
- Duplicate records: `0`
- Target distribution: approximately `88.3% No` and `11.7% Yes`
- `pdays = -1` was treated as a meaningful sentinel for no previous contact rather than an ordinary negative measurement.

### Feature Selection and Leakage

The `duration` variable was excluded from the predictive feature set because it represents the duration of the current contact and can contain post-contact information. This makes the setup more appropriate for prediction before or at the beginning of a campaign.

---

## Train-Test Split

The data was split into:

- **80% training:** 36,168 observations
- **20% test:** 9,043 observations

The split used:

```text
random_state = 42
stratify = y
```

Stratification was used to preserve the class distribution.

---

## Preprocessing

A leakage-aware preprocessing pipeline was used:

### Numerical Features

Numerical features were processed and scaled where required.

### Categorical Features

Categorical features were transformed using one-hot encoding.

The preprocessing transformations were included inside model pipelines so that learned transformations are fitted within the training workflow.

---

## Models

The project evaluates:

1. Majority-Class Baseline
2. Logistic Regression
3. Random Forest
4. Gradient Boosting
5. Tuned Random Forest

### Model Settings

**Logistic Regression**

```text
max_iter=1000
class_weight='balanced'
random_state=42
```

**Random Forest**

```text
n_estimators=200
class_weight='balanced'
n_jobs=-1
random_state=42
```

**Gradient Boosting**

```text
n_estimators=150
learning_rate=0.05
max_depth=3
random_state=42
```

---

## Hyperparameter Tuning

Random Forest was tuned using:

```text
GridSearchCV
3-fold cross-validation
```

The selected parameters were:

```text
max_depth = 20
min_samples_split = 5
n_estimators = 200
```

Best cross-validation F1-score:

```text
0.4648
```

The Tuned Random Forest was selected based on the model-development and cross-validation process, with emphasis on positive-class F1-score and recall. The held-out test set was subsequently used for final evaluation.

The final test set was not used to fit the GridSearchCV hyperparameters.

---

## Evaluation Metrics

The project reports:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

The positive `Yes` class receives particular attention because of the class imbalance.

---

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority-Class Baseline | 88.30% | 0.00% | 0.00% | 0.00% | 0.5000 |
| Logistic Regression | 75.48% | 26.62% | 62.38% | 37.32% | 0.7722 |
| Random Forest | 88.07% | 48.83% | 41.30% | 44.75% | 0.7913 |
| Gradient Boosting | 89.43% | 67.00% | 19.00% | 29.60% | 0.7994 |
| Tuned Random Forest | 85.82% | 41.73% | 53.40% | 46.85% | 0.8002 |

---

## Final Model

The final selected model is the **Tuned Random Forest**.

Configuration:

```text
n_estimators=200
max_depth=20
min_samples_split=5
class_weight='balanced'
random_state=42
```

### Final Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 85.82% |
| Precision | 41.73% |
| Recall | 53.40% |
| F1-score | 46.85% |
| ROC-AUC | 0.8002 |

### Confusion Matrix

```text
TN = 7196
FP = 789
FN = 493
TP = 565
```

A total of 1,282 test observations were misclassified, an error rate of approximately 14.18%.

---

## Error Analysis and Class Imbalance

The target distribution is approximately:

```text
No  = 88.3%
Yes = 11.7%
```

A false positive means a customer is predicted as likely to subscribe but does not subscribe.

A false negative means a customer who subscribes is predicted as not subscribing.

These errors have different operational consequences, so the preferred threshold depends on the relative cost of missed subscribers versus unnecessary outreach.

---

## Threshold

The reported classification results use the default probability threshold:

```text
0.50
```

No separate threshold optimization was performed.

A future version should choose a threshold using validation data and an explicit business objective such as a precision-recall or cost-based criterion.

---

## Feature Importance

Feature importance from the Tuned Random Forest was examined for interpretation.

Important features included variables related to balance, age, contact day, previous campaign outcome, campaign contacts, and days since previous contact.

Feature importance represents predictive association and should not be interpreted as causal evidence.

---

## Computational Cost

Recorded times from the project run:

| Model | Training Time (seconds) | Prediction Time (seconds) |
|---|---:|---:|
| Logistic Regression | 0.1152 | 0.014691 |
| Random Forest | 0.8918 | 0.080378 |
| Gradient Boosting | 5.9508 | 0.032003 |
| Tuned Random Forest | 0.7519 | 0.060667 |

These times are environment-dependent reference measurements. Separate hardware and memory/model-size benchmarking was not performed.

---

## Assumptions, Bias, Uncertainty, and Limitations

### Assumptions

- Training and test distributions are reasonably representative of the intended future campaign population.
- Target labels reasonably represent actual subscription outcomes.
- Selected features contain useful predictive information.

### Bias and Representation Risks

- Historical campaign data may contain representation gaps.
- Customer variables may act as proxies for factors that could create unequal outcomes.
- Subgroup-specific fairness analysis was not performed.

### Uncertainty

The best 3-fold cross-validation F1-score was approximately 0.4648. Confidence intervals and repeated-seed uncertainty estimates were not calculated.

### Generalization

Future campaigns, customer behavior, channels, or population composition may differ from the historical data and cause distribution shift.

### Interpretability

Feature importance indicates predictive association, not causation.

### Responsible Use

The model should be used as a decision-support tool. It should not automatically accept or reject customers and should not be the sole basis for high-impact customer decisions.

---

## Reproducibility

### Software Environment

```text
Python 3.14.6
Pandas 3.0.5
NumPy 2.5.2
Matplotlib 3.11.1
Seaborn 0.13.2
Scikit-learn 1.9.0
```

These versions are also recorded in `requirements.txt`.

### Randomness

```text
random_state=42
```

was used for the train-test split and stochastic models.

### Run Order

1. Open the project folder in VS Code.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Open:

```text
Notebook/bank_marketing_project.ipynb
```

4. Use a clean/restarted kernel.
5. Run the notebook cells sequentially from the beginning.
6. Confirm the final metrics, figures, and result files are produced.

---

## Expected Outputs

The notebook should produce:

- Data audit summaries
- EDA visualizations
- Target distribution
- Exploratory relationship plots
- Feature-importance visualization
- Confusion matrix
- ROC curve comparison
- Model comparison table/figure
- Final evaluation metrics
- Result CSV files under `Output/Results`
- Generated figures under `Output/Figures`

---

## Project Structure

```text
python project/
│
├── Data/
│   └── Raw/
│       ├── bank-full.csv
│       └── bank-names.txt
│
├── Notebook/
│   └── bank_marketing_project.ipynb
│
├── Output/
│   ├── figures/
│   └── Results/
│
├── README.md
│
└── requirements.txt
```

The project uses project-relative paths and does not depend on undocumented local paths.

---

## References

1. UCI Machine Learning Repository. Bank Marketing Dataset.  
   https://archive.ics.uci.edu/dataset/222/bank+marketing

2. Moro, S., Cortez, P., & Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. *Decision Support Systems*, 62, 22–31.

3. Programming in Python — Final-Term Project Requirements, Summer 25–26 Semester.

---

