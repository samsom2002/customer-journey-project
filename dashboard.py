# =========================
# DASHBOARD.PY
# =========================

import os
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# PATH HANDLING (AUTO)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# =========================
# LOAD DATA
# =========================
importance = pd.read_excel(
    os.path.join(OUTPUT_DIR, "feature_importance.xlsx")
)

top_journeys_country = pd.read_excel(
    os.path.join(OUTPUT_DIR, "top_journeys.xlsx"),
    sheet_name="By_Country"
)

win_loss = pd.read_excel(
    os.path.join(OUTPUT_DIR, "win_vs_loss.xlsx")
)

# =========================
# 1️⃣ FEATURE IMPORTANCE
# =========================
plt.figure(figsize=(10, 6))
plt.barh(importance["feature"], importance["importance"])
plt.title("Decision Tree Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# =========================
# 2️⃣ TOP JOURNEYS BY COUNTRY
# =========================
top5_country = top_journeys_country.groupby("Country").head(5)

for country in top5_country["Country"].unique():
    subset = top5_country[top5_country["Country"] == country]

    plt.figure(figsize=(8, 4))
    plt.barh(
        subset["journey"].astype(str),
        subset["count"]
    )
    plt.title(f"Top 5 Journeys – {country}")
    plt.xlabel("Count")
    plt.ylabel("Journey")
    plt.tight_layout()
    plt.show()

# =========================
# 3️⃣ WIN vs LOSS COMPARISON
# =========================
plt.figure(figsize=(6, 4))
plt.bar(
    win_loss["outcome"].map({1: "WIN", 0: "LOSS"}),
    win_loss["count"]
)
plt.title("WIN vs LOSS Distribution")
plt.xlabel("Outcome")
plt.ylabel("Number of Journeys")
plt.tight_layout()
plt.show()

# =========================
# DONE
# =========================
print("Dashboard loaded successfully.")
