<div align="center">

<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
<img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
<img src="https://img.shields.io/badge/Status-Complete-2ea44f?style=for-the-badge"/>

<br/><br/>

# Employee Turnover Analytics

### Predicting and preventing employee churn with interpretable machine learning

<br/>

*A practical course project in AI and Machine Learning*
*by **Hamid Basri***

<br/>

</div>

---

## The Problem

Most companies collect more data about their employees than they know what to do with. Satisfaction surveys, performance reviews, workload metrics, tenure; it is all sitting there. What is rarely there is a system that turns those signals into an early warning before someone has already decided to leave.

That is the gap this project addresses. Using HR data from Portobello Tech, I built an end-to-end machine learning pipeline that predicts employee churn and assigns each person a risk score tied directly to a retention action. The goal is not just a model. It is something HR can actually use.

One design decision shapes everything else here. In this context, missing someone who is about to leave is far more costly than flagging someone who would have stayed. A false negative means losing a person with no chance to intervene. A false positive means an extra conversation. That asymmetry informed every choice, from how I handled class imbalance to which model I deployed in the end.

---

## Pipeline

```
Raw HR Data (14,999 records)
│
├── 1. Quality Audit          Missing values, dtypes, class balance
├── 2. EDA                    Correlation heatmap, distributions, project counts
├── 3. K-Means Clustering     3 exit profiles on satisfaction x evaluation space
├── 4. Preprocessing          One-hot encoding, 80/20 stratified split
├── 5. SMOTE                  Upsampled minority class: 2,857 → 9,142
├── 6. Model Training         Logistic Regression, Random Forest, Gradient Boosting
│                             5-fold cross-validation on each
├── 7. Evaluation             ROC/AUC, confusion matrices, classification reports
└── 8. Retention Scoring      Probability tiers → targeted HR actions
```

---

## Dataset

Source: [Kaggle - HR Analytics by liujiaqi](https://www.kaggle.com/liujiaqi/hr-comma-sepcsv)

| Column                    |    Type    | Description                              |
| :------------------------ | :---------: | :--------------------------------------- |
| `satisfaction_level`    |    float    | Job satisfaction score (0-1)             |
| `last_evaluation`       |    float    | Most recent performance score (0-1)      |
| `number_project`        |     int     | Active projects assigned                 |
| `average_monthly_hours` |     int     | Monthly hours logged at office           |
| `time_spend_company`    |     int     | Tenure in years                          |
| `Work_accident`         |   binary   | Accident during employment (0/1)         |
| `promotion_last_5years` |   binary   | Promoted in last 5 years (0/1)           |
| `Department`            | categorical | Employee's department (10 categories)    |
| `salary`                | categorical | Compensation tier: low / medium / high   |
| `left`                  |   binary   | **Target** — 1 = left, 0 = stayed |

**14,999 records · 10 features · 0 missing values**

---

## Exploratory Analysis

### Correlation Heatmap

Satisfaction is the clearest signal in the data, with a correlation of -0.37 against attrition. Unhappy employees leave, and that pattern is visible well before any model gets involved. Tenure shows a positive correlation, which points to a decision point somewhere in the 4 to 6 year range where people weigh their options and either commit or start looking elsewhere. Workload and project count move together closely enough that they are likely capturing the same underlying pressure rather than two independent stressors.

<img src="images/2_1_correlation_heatmap.png" alt="Correlation Heatmap" width="750" height="500" style="display: block; margin: 0 auto;">

### Distribution Plots

The satisfaction data for employees who left has two peaks, not one. The obvious cluster sits at the low end, burned out or long since disengaged. There is also a second group near the top of the scale that is easy to overlook. These were people who were not particularly unhappy; they just found something better. Monthly hours tell the same story. Attrition spikes at both extremes, with the most stable employees sitting comfortably in the middle.

<img src="images/2_2_1_satisfaction_distribution.png" alt="Satisfaction Distribution" height="400" style="display: block; margin: 0 auto;">
<img src="images/2_2_3_monthly_hours_distribution.png" alt="Average Monthly Hours Distribution" height="400" style="display: block; margin: 0 auto;">

### Project Count by Turnover Status

Employees carrying only 2 projects or juggling 6 and above left at noticeably higher rates than everyone else. The 3 to 5 range is where people tend to stay, busy enough to feel invested but not stretched to the point where something has to give.

<img src="images/2_3_project_count_turnover.png" alt="Project Count by Turnover Status" height="400" style="display: block; margin: 0 auto;">

---

## Clustering: Who Actually Left?

Before training any classifier, I wanted to understand the structure of attrition itself. I filtered to employees who left and clustered them on `satisfaction_level` and `last_evaluation` to see whether churn breaks into recognizable patterns.

It does. k=3 was selected via the elbow method and confirmed by a silhouette score of **0.7934**, the highest value across k=2 through k=8.

<img src="images/3_2_kmeans_elbow_silhouette.png" alt="K-Means Elbow and Silhouette" height="400" style="display: block; margin: 0 auto;">
<img src="images/4_3_smote_resampling.png" alt="K-Means Clusters k=2 to k=8" height="400" style="display: block; margin: 0 auto;">

| Cluster                 | Satisfaction | Evaluation | Profile                                                                                              |
| :---------------------- | :----------: | :--------: | :--------------------------------------------------------------------------------------------------- |
| **Burned Out**    |     Low     |    High    | High performers who kept delivering until they could not. Likely overloaded, undervalued, or both.   |
| **Disengaged**    |     Low     |    Low    | A slow exit. Disengagement showed up in the work long before it showed up in the resignation letter. |
| **Opportunistic** |     High     |    High    | No warning signs. They were doing well until a better opportunity came along and they took it.       |

The third cluster is the hardest to retain reactively because there is nothing obvious to react to. By the time they hand in their notice, the decision is already weeks or months old. Holding onto this group requires staying ahead of it: visible growth paths, competitive pay, and regular honest conversations about what comes next.

---

## Handling Class Imbalance

The dataset skews heavily toward employees who stayed, around 76% stayed and 24% left. Training on that imbalance directly would push models to favor the majority class and underperform on the minority, which is exactly the group that matters most to predict correctly.

I applied SMOTE to the training fold only, after the stratified split. The test set stays untouched so the evaluation reflects real-world conditions rather than an artificially balanced distribution.

| Class      | Before SMOTE |   After SMOTE   |
| :--------- | :----------: | :-------------: |
| Stayed (0) |    9,142    |      9,142      |
| Left (1)   |    2,857    | **9,142** |

<img src="images/4_3_smote_resampling.png" alt="SMOTE Class Balance" height="400" style="display: block; margin: 0 auto;">

---

## Model Results

I trained three classifiers: Logistic Regression as a baseline, Random Forest, and Gradient Boosting. Each was run with 5-fold stratified cross-validation on the resampled training data, then evaluated on the held-out 20% test split.

### Cross-Validation Summary

| Model                   |     Mean F1     |       AUC       |      Recall      |    Precision    |       MCC       |
| :---------------------- | :--------------: | :--------------: | :--------------: | :--------------: | :--------------: |
| **Random Forest** | **0.9846** | **0.9946** | **0.9790** | **0.9804** | **0.9733** |
| Gradient Boosting       |      0.9637      |      0.9858      |      0.9328      |      0.9212      |      0.9040      |
| Logistic Regression     |      0.8005      |      0.8150      |      0.7423      |      0.5067      |      0.4616      |

<img src="images/5_cv_f1_comparison.png" alt="CV F1 Score Comparison" height="400" style="display: block; margin: 0 auto;">

### ROC Curves

<img src="images/6_1_roc_curves.png" alt="ROC Curves - All Models" height="400" style="display: block; margin: 0 auto;">

### Confusion Matrices (Test Set)

| Model                   |      TP      |      FP      |      FN      |       TN       |
| :---------------------- | :-----------: | :----------: | :----------: | :-------------: |
| **Random Forest** | **699** | **14** | **15** | **2,272** |
| Gradient Boosting       |      666      |      57      |      48      |      2,229      |
| Logistic Regression     |      530      |     184     |     184     |      1,770      |

<img src="images/6_2_confusion_matrices.png" alt="Confusion Matrices" height="400" style="display: block; margin: 0 auto;">

### Why Random Forest

Across 3,000 test cases, Random Forest missed 15 employees who actually left and raised only 14 false alarms. For a real-world HR dataset, that is a remarkably clean result: 97.9% recall with precision sitting right alongside it at 98%.

Gradient Boosting is a genuinely strong model, but it misses 48 at-risk employees compared to 15. When recall is the primary concern, that gap is meaningful. Logistic Regression does not hold up here. A precision of 0.507 on the positive class means it is barely better than chance when it flags someone as a flight risk, which rules it out for any serious deployment.

### Why Recall, Not Accuracy

A false negative in this setting is an employee who leaves with no retention intervention at all. A false positive is a manager conversation that did not need to happen. Those outcomes are not remotely equivalent, and chasing overall accuracy would hide exactly the failures that matter most in practice.

| Metric           |         Formula         | Role in This Project                                        |
| :--------------- | :---------------------: | :---------------------------------------------------------- |
| **Recall** |     TP / (TP + FN)     | **Primary** - catch every employee at risk of leaving |
| Precision        |     TP / (TP + FP)     | Secondary - keep HR interventions targeted                  |
| F1               |     2×P×R / (P+R)     | Confirms precision has not collapsed in pursuit of recall   |
| AUC              |     Area under ROC     | Threshold-independent view of model discrimination          |
| MCC              | Correlation coefficient | Most reliable single figure for imbalanced class problems   |

---

## Retention Strategy

After training, every employee in the test set receives a turnover probability from the Random Forest model. That score maps to one of four zones, each with its own level of urgency.

<img src="images/7_2_risk_zones.png" alt="Retention Risk Zones" height="400" style="display: block; margin: 0 auto;">

<div align="center">

<table style="border-collapse:collapse; width:auto;">
  <tr>
    <th style="padding:4px 6px; text-align:left; white-space:nowrap; min-width:210px;">Zone</th>
    <th style="padding:4px 6px; text-align:left; white-space:nowrap; min-width:80px;">Score</th>
    <th style="padding:4px 6px; text-align:right; white-space:nowrap;">Count</th>
    <th style="padding:4px 6px; text-align:left;">Recommended Action</th>
  </tr>

  <tr>
    <td style="padding:4px 6px; white-space:nowrap; min-width:210px;">🟢 Safe</td>
    <td style="padding:4px 6px; white-space:nowrap; min-width:80px;">&lt;20%</td>
    <td style="padding:4px 6px; text-align:right;">2,170</td>
    <td style="padding:4px 6px;">
      No urgent action needed. Keep people engaged through regular check-ins, recognition, and career development conversations.
    </td>
  </tr>

  <tr>
    <td style="padding:4px 6px; white-space:nowrap; min-width:210px;">🟡 Low Risk</td>
    <td style="padding:4px 6px; white-space:nowrap; min-width:80px;">20–60%</td>
    <td style="padding:4px 6px; text-align:right;">125</td>
    <td style="padding:4px 6px;">
      Worth watching closely. Early 1-on-1s, a workload review, and clarity on the growth path can prevent things from drifting further.
    </td>
  </tr>

  <tr>
    <td style="padding:4px 6px; white-space:nowrap; min-width:210px;">🟠 Medium Risk</td>
    <td style="padding:4px 6px; white-space:nowrap; min-width:80px;">60–90%</td>
    <td style="padding:4px 6px; text-align:right;">57</td>
    <td style="padding:4px 6px;">
      Time to act. Role adjustments, mentorship, a frank look at compensation, and a clear promotion timeline can still turn this around.
    </td>
  </tr>

  <tr>
    <td style="padding:4px 6px; white-space:nowrap; min-width:210px;">🔴 High Risk</td>
    <td style="padding:4px 6px; white-space:nowrap; min-width:80px;">&gt;90%</td>
    <td style="padding:4px 6px; text-align:right;">648</td>
    <td style="padding:4px 6px;">
      Move fast. Bring in leadership, make a direct retention offer, and start succession planning in parallel because not every conversation ends with yes.
    </td>
  </tr>
</table>

</div>

648 employees scored above 90%. Many of them likely sit in the Burned Out or Disengaged clusters from earlier in the analysis, people whose frustration has been compounding quietly for some time. The model surfaces them while there is still a window to act. Whether that window stays open depends on how quickly HR moves.

---

## Tech Stack

```
Python 3.10+
├── numpy            2.4.3     Numerical operations
├── pandas           3.0.2     Data wrangling and feature engineering
├── scikit-learn     1.8.0     Models, cross-validation, metrics, preprocessing
├── imbalanced-learn 0.14.1    SMOTE oversampling
├── seaborn          0.13.2    Statistical plots
├── matplotlib                 Base visualisation
├── plotly                     Interactive charts
└── jupyter                    Notebook environment
```

---

## Project Structure

```
employee-turnover-analytics/
│
├── employee_turnover_analytics.ipynb    # Full pipeline, step by step
├── environment.yml                      # Conda environment (Python 3.11, all deps pinned)
├── requirements.txt                     # pip / uv dependencies
├── README.md
│
├── images/                              # Notebook output images
│   ├── correlation_heatmap.png
│   ├── satisfaction_distribution.png
│   ├── monthly_hours_distribution.png
│   ├── project_count_bar.png
│   ├── kmeans_elbow_silhouette.png
│   ├── kmeans_clusters.png
│   ├── smote_balance.png
│   ├── cv_f1_comparison.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   └── retention_risk_zones.png
│
└── data/
    └── HR_comma_sep.csv                 # Source data (download from Kaggle)
```

---

## Getting Started

Clone the repo and move into the project directory.

```bash
git clone https://github.com/HamidBasri/employee-turnover-analytics.git
cd employee-turnover-analytics
```

Download `HR_comma_sep.csv` from [Kaggle](https://www.kaggle.com/liujiaqi/hr-comma-sepcsv) and drop it into `data/`. Then set up your environment using whichever option suits you.

### Option 1 - Conda (recommended)

This gives you the closest match to the environment the notebook was originally built in: Python 3.11 with every dependency pinned and nothing left to chance.

```bash
conda env create -f environment.yml
conda activate AIML
```

### Option 2 - uv + virtual environment

If you already have Python 3.10+ and prefer not to use Conda, uv handles the virtual environment and installs dependencies significantly faster than pip.

```bash
uv venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

### Option 3 - uv only

No virtual environment, no extra steps. Fine for a quick run-through if dependency isolation is not a concern.

```bash
uv pip install -r requirements.txt
```

Then open the notebook:

```bash
jupyter notebook employee_turnover_analytics.ipynb
```

Each section is self-contained and labeled to match the pipeline steps above.

---

<div align="center">

**Hamid Basri**

Practical Course in AI and Machine Learning

<br/>

[![Website](https://img.shields.io/badge/Website-basri.co.uk-000000?style=flat-square&logo=google-chrome&logoColor=white)](https://www.basri.co.uk)
[![GitHub](https://img.shields.io/badge/GitHub-HamidBasri-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/HamidBasri)
[![Email](https://img.shields.io/badge/Email-dev.hamidbasri@gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:dev.hamidbasri@gmail.com)

<br/>

<img src="https://img.shields.io/badge/Best_Model-Random_Forest-2ea44f?style=flat-square"/>
<img src="https://img.shields.io/badge/AUC-0.9946-0075ca?style=flat-square"/>
<img src="https://img.shields.io/badge/Recall-97.9%25-e36209?style=flat-square"/>
<img src="https://img.shields.io/badge/F1_Score-0.9846-8957e5?style=flat-square"/>

</div>
