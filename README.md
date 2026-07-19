# data-collection-and-cleaning-
# Employee Data Cleaning — Task 1

**RD Infro Technology — AI Internship**

A pandas-based data cleaning pipeline that takes a messy, real-world-style employee dataset and turns it into a clean, validated, analysis-ready CSV.

## 📋 Overview

Raw HR data is rarely clean. This project loads a messy employee dataset, systematically identifies data quality issues, fixes them, and produces a validated output — with every step logged so the cleaning process is fully auditable.

**Goal:** Load raw employee data, identify data quality issues, and clean it using pandas so it's ready for analysis or ML model training.

## 🛠️ Tools

- Python
- pandas
- NumPy
- Jupyter Notebook

## 📂 Files

| File | Description |
|---|---|
| `Task1_Data_Cleaning.ipynb` | Main Jupyter Notebook — step-by-step cleaning process with explanations |
| `raw_employee_data.csv` | Raw, messy input dataset |
| `cleaned_employee_data.csv` | Final cleaned output dataset |

## 🧹 Data Quality Issues Handled

- **Duplicate rows** — exact duplicates removed
- **Inconsistent text formatting** — City/Department values standardized (casing, whitespace) so `"bangalore"`, `"Bangalore "`, `"BANGALORE"` all collapse to one value
- **Missing values**
  - Categorical columns (City, Department) → filled with the mode
  - Numeric columns (Age, Salary) → filled with the median
- **Invalid / out-of-range values** — ages outside 18–65 and salaries outside ₹10k–500k are treated as data-entry errors and replaced with the median
- **Mixed date formats** — `JoinDate` values in ISO, `DD-MM-YYYY`, and `MM/DD/YYYY` are all parsed into a single consistent format
- **Row order** — cleaning operations (`drop_duplicates`, `fillna`, etc.) don't preserve original order, so rows are re-sorted by ID before saving

## 🚀 How to Run

1. Clone the repo
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```
2. Install dependencies
   ```bash
   pip install pandas numpy jupyter
   ```
3. Launch the notebook
   ```bash
   jupyter notebook Task1_Data_Cleaning.ipynb
   ```
4. Run all cells: **Kernel → Restart & Run All**
   (Running all cells top-to-bottom in one pass ensures every cleaning step — including the final sort — is applied before the output is saved.)

The cleaned file is written to `cleaned_employee_data.csv` in the same directory.

## 📊 Example Output

```
Final shape: (40, 9)

Remaining missing values:
EmpID         0
Name          0
Age           0
City          0
Salary        0
Department    0
JoinDate      0
Age_norm      0
Salary_norm   0
dtype: int64

Remaining duplicates: 0
```

## ✅ Result

A fully validated dataset with zero missing values, zero duplicates, standardized categories, valid numeric ranges, consistent date formatting, min-max normalized numeric columns (`Age_norm`, `Salary_norm`) for ML use, and rows sorted in sequential ID order — ready for exploratory data analysis or model training.

## 📈 Next Steps

- Proceed to **Task 2: Exploratory Data Analysis (EDA)**
- Use `Age_norm` / `Salary_norm` as features for ML model training

---

*Part of the AI Internship program at RD Infro Technology.*
