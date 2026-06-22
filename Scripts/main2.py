import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

PEOPLE = ["pari", "yatri", "aneek"]
ACTIVITIES = ["reading", "chess", "song", "reel"]

results = []

for person in PEOPLE:
    for activity in ACTIVITIES:

        file = f"{person}_{activity}.csv"

        if not os.path.exists(file):
            continue

        df = pd.read_csv(file)

        alpha = df["lowAlpha"].mean() + df["highAlpha"].mean()
        beta = df["lowBeta"].mean() + df["highBeta"].mean()
        gamma = df["lowGamma"].mean() + df["midGamma"].mean()

        results.append({
            "person": person,
            "activity": activity,
            "attention": df["attention"].mean(),
            "meditation": df["meditation"].mean(),
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "delta": df["delta"].mean(),
            "theta": df["theta"].mean()
        })

means = pd.DataFrame(results)

means["cognitive_score"] = (
        means["attention"]*0.4 +
        means["beta"]*0.3 +
        means["gamma"]*0.2 +
        means["alpha"]*0.1
)

# ----------------------------------------
# Function
# ----------------------------------------

def save_metric_chart(metric, title):

    pivot = means.pivot(
        index="activity",
        columns="person",
        values=metric
    )

    plt.figure(figsize=(10,6))
    pivot.plot(kind="bar")

    plt.title(title, fontsize=15)
    plt.ylabel(metric.capitalize())
    plt.xlabel("Activity")
    plt.xticks(rotation=0)

    plt.tight_layout()

    filename = f"{metric}_comparison.png"
    plt.savefig(filename, dpi=300)
    plt.close()

    print("Saved:", filename)

# ----------------------------------------
# Generate Charts
# ----------------------------------------

save_metric_chart(
    "attention",
    "Attention Comparison"
)

save_metric_chart(
    "meditation",
    "Meditation Comparison"
)

save_metric_chart(
    "alpha",
    "Alpha Wave Comparison"
)

save_metric_chart(
    "beta",
    "Beta Wave Comparison"
)

save_metric_chart(
    "gamma",
    "Gamma Wave Comparison"
)

save_metric_chart(
    "delta",
    "Delta Wave Comparison"
)

save_metric_chart(
    "theta",
    "Theta Wave Comparison"
)

save_metric_chart(
    "cognitive_score",
    "Overall Cognitive Score"
)