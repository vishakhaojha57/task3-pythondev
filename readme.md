# Task 3 — Data Analysis Project (Pandas)

> Analyze a real-world housing dataset using Python & Pandas — clean it, explore it, visualize it, and extract meaningful insights.



## Objective

Load the California Housing dataset, clean missing/incorrect data, apply filtering, grouping and aggregation, generate visualizations, and summarize key insights.



## Dataset

| Field | Details |
|---|---|
| **Name** | California Housing Dataset |
| **Source** | (https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv) |
| **Rows** | 20,640 |
| **Columns** | 9 numeric + 1 categorical (`ocean_proximity`) |

### Columns

| Column | Description |
|---|---|
| `longitude` / `latitude` | Geographic coordinates |
| `housing_median_age` | Median age of houses in block |
| `total_rooms` | Total rooms in block |
| `total_bedrooms` | Total bedrooms (had 207 missing values) |
| `population` | Population in block |
| `households` | Number of households |
| `median_income` | Median household income |
| `median_house_value` | **Target** — median house price ($) |
| `ocean_proximity` | Categorical — distance from ocean |

---

## Setup & Run

### Google Colab 

1. Open [colab.research.google.com](https://colab.research.google.com) → **New Notebook**
2. Copy-paste each cell from `task3_analysis.py` in order
3. Click **Runtime → Run All**
4. Dataset downloads automatically — no manual upload needed

##  Steps Performed

### Step 1 — Load & Inspect
```python
import pandas as pd
df = pd.read_csv("housing.csv")
display(df.head())
df.info()
display(df.describe())
```

### Step 2 — Data Cleaning
```python
# Drop missing values
df_clean = df.dropna()

# Remove invalid rows
df_clean = df_clean[df_clean['median_house_value'] > 0]

# IQR outlier removal
Q1 = df_clean['median_house_value'].quantile(0.25)
Q3 = df_clean['median_house_value'].quantile(0.75)
IQR = Q3 - Q1
df_clean = df_clean[
    (df_clean['median_house_value'] >= Q1 - 1.5 * IQR) &
    (df_clean['median_house_value'] <= Q3 + 1.5 * IQR)
]

# Add derived column
df_clean['rooms_per_household'] = (df_clean['total_rooms'] / df_clean['households']).round(2)
```

### Step 3 — Filtering
```python
high_value = df_clean[df_clean['median_house_value'] > 300000]
low_income = df_clean[df_clean['median_income'] < 2.0]
new_homes  = df_clean[df_clean['housing_median_age'] <= 15]
```

### Step 4 — Grouping & Aggregation
```python
# Group by housing age bracket
df_clean['age_group'] = pd.cut(df_clean['housing_median_age'],
    bins=[0, 15, 30, 45, 60],
    labels=['New (0-15)', 'Mid (15-30)', 'Older (30-45)', 'Old (45+)'])

age_stats = df_clean.groupby('age_group', observed=True).agg(
    avg_house_value  = ('median_house_value', 'mean'),
    avg_income       = ('median_income',      'mean'),
    total_properties = ('median_house_value', 'count'),
).round(2)

# Group by income bracket & ocean proximity
```

### Step 5 — Visualizations
```python
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
# Chart 1 — House value distribution (histogram)
# Chart 2 — Income vs House value (scatter)
# Chart 3 — Avg value by age group (bar)
# Chart 4 — Avg value by income bracket (bar)
# Chart 5 — Correlation heatmap
# Chart 6 — House value by ocean proximity (box plot)
plt.savefig('housing_analysis.png', dpi=150)
```

### Step 6 — Insights Summary
Key findings printed to console at the end of the script.

---

## Results

### Cleaning Results

| Step | Result |
|---|---|
| Missing values found | 207 rows in `total_bedrooms` |
| After `dropna()` | 20,433 rows remaining |
| Outliers removed | Extreme values via IQR method |
| New column added | `rooms_per_household` |

### Aggregation Summary

| Metric | Value |
|---|---|
| Mean house value | $206,855 |
| Median house value | $179,700 |
| Max house value | $500,001 |
| Avg median income | 3.87 |
| Avg housing age | 28.6 years |

---

## Key Insights

1. **Income is the #1 driver of house value** — Correlation ~0.69. Very High income areas average 3–4× more than Very Low income areas.
2. **Ocean proximity significantly impacts price** — ISLAND and NEAR OCEAN homes are the most expensive; INLAND homes are cheapest.
3. **Housing age has minimal effect on price** — Older homes in prime locations hold or exceed value of newer inland homes.
4. **Missing data was minimal** — Only 1% of rows had missing values, safely removed with `dropna()`.
5. **Most homes are under $300,000** — Distribution is right-skewed with ~70% of homes below $300k.

---

## Libraries Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, cleaning, grouping, aggregation |
| `matplotlib` | Plotting charts and saving figures |
| `seaborn` | Heatmap and styled visualizations |


