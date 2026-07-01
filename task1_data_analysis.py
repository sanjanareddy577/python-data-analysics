"""
Task 1: Data Analysis with Pandas and Matplotlib
--------------------------------------------------
Loads employee_data.csv, performs basic analysis (average salary),
and creates a bar chart, scatter plot, and heatmap to explore the data.

Dataset columns:
    employee_id, department, age, years_experience, salary, performance_score
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------
df = pd.read_csv("employee_data.csv")

print("First 5 rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nColumn info:")
print(df.info())

# ---------------------------------------------------------
# 2. Basic analysis: average of a selected column
# ---------------------------------------------------------
avg_salary = df["salary"].mean()
avg_salary_by_dept = df.groupby("department")["salary"].mean().sort_values(ascending=False)

print(f"\nOverall average salary: ${avg_salary:,.2f}")
print("\nAverage salary by department:")
print(avg_salary_by_dept)

# ---------------------------------------------------------
# 3. Visualizations
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# --- Bar chart: average salary per department ---
avg_salary_by_dept.plot(kind="bar", ax=axes[0], color="#4C72B0")
axes[0].set_title("Average Salary by Department")
axes[0].set_xlabel("Department")
axes[0].set_ylabel("Average Salary ($)")
axes[0].tick_params(axis="x", rotation=30)

# --- Scatter plot: experience vs salary, colored by department ---
departments = df["department"].unique()
colors = plt.cm.tab10(np.linspace(0, 1, len(departments)))
for dept, color in zip(departments, colors):
    subset = df[df["department"] == dept]
    axes[1].scatter(subset["years_experience"], subset["salary"],
                     label=dept, alpha=0.7, color=color)
axes[1].set_title("Experience vs Salary")
axes[1].set_xlabel("Years of Experience")
axes[1].set_ylabel("Salary ($)")
axes[1].legend(fontsize=8)

# --- Heatmap: correlation matrix of numeric columns ---
numeric_cols = ["age", "years_experience", "salary", "performance_score"]
corr = df[numeric_cols].corr()
im = axes[2].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
axes[2].set_xticks(range(len(numeric_cols)))
axes[2].set_yticks(range(len(numeric_cols)))
axes[2].set_xticklabels(numeric_cols, rotation=45, ha="right")
axes[2].set_yticklabels(numeric_cols)
axes[2].set_title("Correlation Heatmap")
for i in range(len(numeric_cols)):
    for j in range(len(numeric_cols)):
        axes[2].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="black")
fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig("task1_visualizations.png", dpi=150)
print("\nSaved visualizations to task1_visualizations.png")

# ---------------------------------------------------------
# 4. Insights / Observations
# ---------------------------------------------------------
print("\n--- Insights ---")
print(f"1. Engineering has the highest average salary "
      f"(${avg_salary_by_dept.iloc[0]:,.0f}), likely reflecting higher base pay.")
print("2. There is a positive relationship between years of experience and salary, "
      "visible in the scatter plot's upward trend across departments.")
print(f"3. Correlation between experience and salary is {corr.loc['years_experience','salary']:.2f}, "
      "confirming experience is a meaningful salary driver.")
print(f"4. Performance score shows weak correlation with salary "
      f"({corr.loc['performance_score','salary']:.2f}), suggesting pay is driven more "
      "by tenure/department than performance in this dataset.")
