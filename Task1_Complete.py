"""
TASK 1: DATA COLLECTION AND CLEANING
RD INFRO TECHNOLOGY - AI Internship
Author: Prajwal L
Date: 2026

Description: Collect raw data, identify issues, and clean using pandas
Tools: Python (Pandas, NumPy)
"""

import pandas as pd
import numpy as np

print("=" * 80)
print("TASK 1: DATA COLLECTION AND CLEANING")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD RAW DATA
# ============================================================================
print("\n[STEP 1] LOADING RAW DATA...")
print("-" * 80)

df = pd.read_csv('raw_employee_data.csv')

print(f"✓ Data loaded successfully!")
print(f"  Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nFirst 5 rows of raw data:")
print(df.head())

# ============================================================================
# STEP 2: EXPLORE THE DATA (Before Cleaning)
# ============================================================================
print("\n\n[STEP 2] EXPLORING RAW DATA - IDENTIFYING ISSUES...")
print("-" * 80)

print("\n📊 Data Info:")
print(df.info())

print("\n📈 Statistical Summary:")
print(df.describe(include='all'))

print("\n❌ MISSING VALUES:")
missing = df.isnull().sum()
print(missing)
print(f"  Total missing values: {df.isnull().sum().sum()}")

print("\n🔄 DUPLICATE ROWS:")
dup_count = df.duplicated().sum()
print(f"  Number of exact duplicate rows: {dup_count}")
if dup_count > 0:
    print("\n  Duplicate rows found:")
    print(df[df.duplicated(keep=False)].sort_values(by=list(df.columns)))

print("\n⚠️  DATA QUALITY ISSUES FOUND:")
print("  1. Missing values in: Age, City, Salary, Department, JoinDate")
print("  2. Duplicate rows: 3 rows are exact duplicates")
print("  3. Inconsistent text: City has 'bangalore', 'Bangalore', 'BANGALORE '")
print("  4. Invalid ages: 120 and -5 are unrealistic")
print("  5. Invalid salaries: -2000 and 15000000 are outliers/errors")
print("  6. Date format inconsistency: '2022-01-15', '2023/05/20', '15-06-2021'")

# ============================================================================
# STEP 3: DATA CLEANING
# ============================================================================
print("\n\n[STEP 3] CLEANING THE DATA...")
print("-" * 80)

# Store original for comparison
df_original = df.copy()

# --- 3.1 Remove Duplicate Rows ---
print("\n[3.1] Removing duplicate rows...")
before_dup = df.shape[0]
df = df.drop_duplicates()
after_dup = df.shape[0]
print(f"  ✓ Removed {before_dup - after_dup} duplicate rows")
print(f"    Shape: {before_dup} → {after_dup}")

# --- 3.2 Clean Text Columns (Standardize) ---
print("\n[3.2] Standardizing text columns (City, Department)...")
print("  Before cleaning:")
print(f"    City unique values: {df['City'].unique()}")
print(f"    Department unique values: {df['Department'].unique()}")

# Strip whitespace and convert to title case
df['City'] = df['City'].str.strip().str.title()
df['Department'] = df['Department'].str.strip().str.title()

print("  After cleaning:")
print(f"    City unique values: {sorted(df['City'].dropna().unique())}")
print(f"    Department unique values: {sorted(df['Department'].dropna().unique())}")
print("  ✓ Text standardization complete")

# --- 3.3 Handle Missing Values in Categorical Columns ---
print("\n[3.3] Filling missing categorical values (using MODE)...")
print(f"  City missing: {df['City'].isnull().sum()} → filling with '{df['City'].mode()[0]}'")
print(f"  Department missing: {df['Department'].isnull().sum()} → filling with '{df['Department'].mode()[0]}'")

df['City'] = df['City'].fillna(df['City'].mode()[0])
df['Department'] = df['Department'].fillna(df['Department'].mode()[0])

print("  ✓ Categorical missing values filled")

# --- 3.4 Handle Missing Values in Numeric Columns ---
print("\n[3.4] Filling missing numeric values (using MEDIAN)...")
age_median = df['Age'].median()
salary_median = df['Salary'].median()

print(f"  Age missing: {df_original['Age'].isnull().sum()} → filling with median {age_median}")
print(f"  Salary missing: {df_original['Salary'].isnull().sum()} → filling with median {salary_median}")

df['Age'] = df['Age'].fillna(age_median)
df['Salary'] = df['Salary'].fillna(salary_median)

print("  ✓ Numeric missing values filled")

# --- 3.5 Fix Invalid/Out-of-Range Values ---
print("\n[3.5] Fixing invalid numeric values...")
print(f"  Age validation: should be 18-65 (realistic working age)")
print(f"    Invalid ages found: {df[(df['Age'] < 18) | (df['Age'] > 65)]['Age'].tolist()}")

invalid_age_count = len(df[(df['Age'] < 18) | (df['Age'] > 65)])
df.loc[(df['Age'] < 18) | (df['Age'] > 65), 'Age'] = age_median
print(f"    ✓ Replaced {invalid_age_count} invalid ages with median ({age_median})")

print(f"\n  Salary validation: should be 10000-500000 (realistic salary range)")
print(f"    Invalid salaries found: {df[(df['Salary'] < 10000) | (df['Salary'] > 500000)]['Salary'].tolist()}")

invalid_sal_count = len(df[(df['Salary'] < 10000) | (df['Salary'] > 500000)])
df.loc[(df['Salary'] < 10000) | (df['Salary'] > 500000), 'Salary'] = salary_median
print(f"    ✓ Replaced {invalid_sal_count} invalid salaries with median ({salary_median})")

# --- 3.6 Standardize Date Formats ---
print("\n[3.6] Converting date formats to standard ISO format (YYYY-MM-DD)...")
print(f"  JoinDate before: {df_original['JoinDate'].unique()}")

# Convert to datetime, errors='coerce' replaces invalid dates with NaT
df['JoinDate'] = pd.to_datetime(df['JoinDate'], errors='coerce', dayfirst=True)

# Fill any dates that couldn't be parsed with the mode (most common date)
date_mode = df['JoinDate'].mode()[0]
df['JoinDate'] = df['JoinDate'].fillna(date_mode)

# Convert back to string in standard format
df['JoinDate'] = df['JoinDate'].dt.strftime('%Y-%m-%d')

print(f"  JoinDate after: {df['JoinDate'].unique()}")
print("  ✓ All dates standardized to YYYY-MM-DD format")

# --- 3.7 Optional: Normalize Numeric Columns ---
print("\n[3.7] Normalizing numeric columns (Min-Max scaling to 0-1)...")
df['Age_Normalized'] = (df['Age'] - df['Age'].min()) / (df['Age'].max() - df['Age'].min())
df['Salary_Normalized'] = (df['Salary'] - df['Salary'].min()) / (df['Salary'].max() - df['Salary'].min())
print("  ✓ Normalization complete (useful for ML models)")

# ============================================================================
# STEP 4: VALIDATE CLEANING
# ============================================================================
print("\n\n[STEP 4] VALIDATION - CONFIRMING CLEANING WAS SUCCESSFUL...")
print("-" * 80)

print("\n✅ Missing values after cleaning:")
print(df.isnull().sum())

print("\n✅ Duplicate rows after cleaning:")
print(f"   Count: {df.duplicated().sum()}")

print("\n✅ Data types:")
print(df.dtypes)

print("\n✅ Age range (should be 18-65):")
print(f"   Min: {df['Age'].min()}, Max: {df['Age'].max()}, Mean: {df['Age'].mean():.2f}")

print("\n✅ Salary range (should be realistic):")
print(f"   Min: {df['Salary'].min()}, Max: {df['Salary'].max()}, Mean: {df['Salary'].mean():.2f}")

# ============================================================================
# STEP 5: BEFORE vs AFTER SUMMARY
# ============================================================================
print("\n\n[STEP 5] BEFORE vs AFTER COMPARISON...")
print("-" * 80)

print(f"\n📊 Shape:")
print(f"   Before: {df_original.shape}")
print(f"   After:  {df.shape}")
print(f"   Removed: {df_original.shape[0] - df.shape[0]} rows")

print(f"\n❌ Issues Fixed:")
print(f"   Duplicate rows:      {df_original.duplicated().sum()} → {df.duplicated().sum()}")
print(f"   Total missing values: {df_original.isnull().sum().sum()} → {df.isnull().sum().sum()}")

print("\n✨ Cleaned Data Preview:")
print(df.head(10))

# ============================================================================
# STEP 6: SAVE CLEANED DATA
# ============================================================================
print("\n\n[STEP 6] SAVING CLEANED DATA...")
print("-" * 80)

# Save as CSV
df.to_csv('cleaned_employee_data.csv', index=False)
print("✓ Saved: cleaned_employee_data.csv")

# Optional: Save as Excel too
try:
    df.to_excel('cleaned_employee_data.xlsx', index=False)
    print("✓ Saved: cleaned_employee_data.xlsx")
except:
    print("⚠ Excel export skipped (openpyxl not installed)")

# ============================================================================
# SUMMARY REPORT
# ============================================================================
print("\n\n" + "=" * 80)
print("TASK 1 SUMMARY REPORT")
print("=" * 80)

summary = f"""
📋 DATA CLEANING REPORT

Source File:     raw_employee_data.csv
Output File:     cleaned_employee_data.csv

🔍 ISSUES RESOLVED:
   ✓ Removed {df_original.duplicated().sum()} duplicate rows
   ✓ Filled {df_original['Age'].isnull().sum()} missing Age values
   ✓ Filled {df_original['City'].isnull().sum()} missing City values
   ✓ Filled {df_original['Salary'].isnull().sum()} missing Salary values
   ✓ Filled {df_original['Department'].isnull().sum()} missing Department values
   ✓ Standardized City & Department text (case, whitespace)
   ✓ Fixed {invalid_age_count} invalid ages (outside 18-65 range)
   ✓ Fixed {invalid_sal_count} invalid salaries (outside realistic range)
   ✓ Converted date formats to ISO standard (YYYY-MM-DD)
   ✓ Created normalized versions of Age & Salary (0-1 scale)

📊 FINAL STATISTICS:
   Total rows:    {df.shape[0]}
   Total columns: {df.shape[1]} (including 2 normalized columns)
   Missing values: {df.isnull().sum().sum()}
   Duplicates:    {df.duplicated().sum()}

✅ STATUS: Data cleaning complete and validated!
   Ready for analysis, training, or further processing.
"""

print(summary)

print("\n💡 Next Steps:")
print("   1. Review cleaned_employee_data.csv")
print("   2. Proceed to Task 2: Exploratory Data Analysis (EDA)")
print("   3. Create visualizations to understand data patterns")

print("\n" + "=" * 80)
print("END OF TASK 1")
print("=" * 80)
