import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import os

# =========================
# CONFIG
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FILE_PATH = os.path.join(BASE_DIR, "data_all.xlsx")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)
# =========================
# 1. Load & Clean Data
# =========================
df = pd.read_excel(FILE_PATH, sheet_name="data")
df["activity_date"] = pd.to_datetime(df["activity_date"])
df["outcome"] = (df["opportunity_stage"] == "Won").astype(int)
df["account"] = df["who_id"]

df = df[["account", "activity_date", "types", "Country", "solution", "outcome"]].dropna()

print("Data loaded and cleaned")

# =========================
# 2. Build Journeys
# =========================
journeys = (
    df.sort_values("activity_date")
      .groupby(["account", "Country", "solution", "outcome"])["types"]
      .apply(tuple)
      .reset_index(name="journey")
)

# =========================
# 3. Top Journeys
# =========================
def top_paths(df, group_cols, top_n=5):
    return (
        df.groupby(group_cols + ["journey"])
          .size()
          .reset_index(name="count")
          .sort_values("count", ascending=False)
          .groupby(group_cols)
          .head(top_n)
    )

top_country = top_paths(journeys, ["Country"])
top_solution = top_paths(journeys, ["solution"])
top_country_solution = top_paths(journeys, ["Country", "solution"])

# =========================
# 4. Prepare Data for DT
# =========================
actions = journeys["journey"].apply(pd.Series).stack().reset_index(level=1, drop=True)
actions.name = "action"

action_features = (
    actions.groupby([actions.index, actions])
           .size()
           .unstack(fill_value=0)
)

dt_data = journeys.join(action_features).fillna(0)

X = dt_data.drop(columns=["account", "journey", "outcome"])
y = dt_data["outcome"]

categorical = ["Country", "solution"]
numerical = [c for c in X.columns if c not in categorical]

# =========================
# 5. Train Decision Tree
# =========================
preprocessor = ColumnTransformer(
    [
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numerical),
    ]
)

model = Pipeline(
    [
        ("prep", preprocessor),
        ("dt", DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=42)),
    ]
)

model.fit(X, y)

print("Decision Tree trained successfully")

# =========================
# 6. Feature Importance
# =========================
feature_names = model.named_steps["prep"].get_feature_names_out()
importances = model.named_steps["dt"].feature_importances_

importance_df = (
    pd.DataFrame({"feature": feature_names, "importance": importances})
      .sort_values("importance", ascending=False)
)

# =========================
# 7. Visualize Decision Tree
# =========================
plt.figure(figsize=(24, 10))
plot_tree(
    model.named_steps["dt"],
    feature_names=feature_names,
    class_names=["Loss", "Win"],
    filled=True,
    max_depth=3
)
plt.savefig(f"{OUTPUT_DIR}/decision_tree.png")
plt.close()

# =========================
# 8. WIN vs LOSS Comparison
# =========================
win_loss = (
    journeys.groupby("outcome")["journey"]
    .value_counts()
    .reset_index(name="count")
)

# =========================
# 9. Export to Excel
# =========================
importance_df.to_excel(f"{OUTPUT_DIR}/feature_importance.xlsx", index=False)

with pd.ExcelWriter(f"{OUTPUT_DIR}/top_journeys.xlsx") as writer:
    top_country.to_excel(writer, sheet_name="By_Country", index=False)
    top_solution.to_excel(writer, sheet_name="By_Solution", index=False)
    top_country_solution.to_excel(writer, sheet_name="By_Country_Solution", index=False)

win_loss.to_excel(f"{OUTPUT_DIR}/win_vs_loss.xlsx", index=False)

print("All results exported successfully")
