import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# =====================================================
# CONFIG
# =====================================================

PEOPLE = ["pari", "yatri", "aneek"]
ACTIVITIES = ["reading", "chess", "song", "reel"]

# =====================================================
# SAFE MEAN FUNCTION
# =====================================================

def safe_mean(df, col):
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").mean()
    return 0

# =====================================================
# LOAD DATA
# =====================================================

results = []

print("="*60)
print("Loading EEG Files")
print("="*60)

for person in PEOPLE:
    for activity in ACTIVITIES:

        filename = f"{person}_{activity}.csv"

        if not os.path.exists(filename):
            print(f"Missing: {filename}")
            continue

        try:

            df = pd.read_csv(filename)

            print(f"Loaded: {filename} ({len(df)} rows)")

            alpha = (
                safe_mean(df, "lowAlpha")
                + safe_mean(df, "highAlpha")
            )

            beta = (
                safe_mean(df, "lowBeta")
                + safe_mean(df, "highBeta")
            )

            gamma = (
                safe_mean(df, "lowGamma")
                + safe_mean(df, "midGamma")
            )

            results.append({
                "person": person,
                "activity": activity,

                "attention": safe_mean(df, "attention"),
                "meditation": safe_mean(df, "meditation"),

                "delta": safe_mean(df, "delta"),
                "theta": safe_mean(df, "theta"),

                "alpha": alpha,
                "beta": beta,
                "gamma": gamma
            })

        except Exception as e:
            print(f"Error reading {filename}")
            print(e)

# =====================================================
# CHECK DATA
# =====================================================

means = pd.DataFrame(results)

print("\n")
print("="*60)
print("DATA SUMMARY")
print("="*60)

print(means.head())

if len(means) == 0:
    print("No valid EEG data found.")
    exit()

# =====================================================
# PERSON AVERAGES
# =====================================================

person_avg = means.groupby("person").mean(numeric_only=True)

print("\n")
print("="*60)
print("PERSON AVERAGES")
print("="*60)
print(person_avg)

# =====================================================
# SCORE CALCULATIONS
# =====================================================

person_avg["focus_score"] = (
    person_avg["attention"] * 0.5 +
    person_avg["beta"] * 0.3 +
    person_avg["gamma"] * 0.2
)

person_avg["relax_score"] = (
    person_avg["meditation"] * 0.6 +
    person_avg["alpha"] * 0.4
)

person_avg["creativity_score"] = (
    person_avg["theta"] * 0.7 +
    person_avg["alpha"] * 0.3
)

person_avg["drowsiness_score"] = (
    person_avg["delta"] * 0.6 +
    person_avg["theta"] * 0.4
)

person_avg["task_score"] = (
    person_avg["attention"] +
    person_avg["beta"]
)

person_avg["overall_score"] = (
    person_avg["focus_score"] * 0.40 +
    person_avg["relax_score"] * 0.20 +
    person_avg["creativity_score"] * 0.10 +
    person_avg["task_score"] * 0.30
)

# =====================================================
# SAVE REPORT
# =====================================================

person_avg.round(2).to_csv(
    "EEG_Cognitive_Report.csv"
)

print("\nSaved: EEG_Cognitive_Report.csv")

# =====================================================
# WINNERS
# =====================================================

most_focused = person_avg["focus_score"].idxmax()
most_relaxed = person_avg["relax_score"].idxmax()
most_creative = person_avg["creativity_score"].idxmax()
most_drowsy = person_avg["drowsiness_score"].idxmax()
most_task = person_avg["task_score"].idxmax()
best_overall = person_avg["overall_score"].idxmax()

# =====================================================
# PRINT REPORT
# =====================================================

print("\n")
print("="*70)
print("EEG COGNITIVE ANALYSIS")
print("="*70)

print(f"Most Focused Person      : {most_focused}")
print(f"Most Relaxed Person      : {most_relaxed}")
print(f"Most Creative Person     : {most_creative}")
print(f"Most Drowsy Person       : {most_drowsy}")
print(f"Most Task Driven Person  : {most_task}")
print(f"Best Overall Performer  : {best_overall}")

# =====================================================
# OVERALL CHART
# =====================================================

plt.figure(figsize=(8,5))

scores = person_avg["overall_score"]

bars = plt.bar(
    scores.index,
    scores.values
)

for bar in bars:

    h = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        h,
        f"{h:.1f}",
        ha="center",
        va="bottom"
    )

plt.title("Overall EEG Performance Score")
plt.ylabel("Score")
plt.xlabel("Participant")

plt.tight_layout()

plt.savefig(
    "overall_performance.png",
    dpi=300
)

plt.close()

print("Saved: overall_performance.png")

# =====================================================
# ACTIVITY WINNERS
# =====================================================

means["activity_score"] = (
    means["attention"] * 0.4 +
    means["beta"] * 0.3 +
    means["gamma"] * 0.2 +
    means["alpha"] * 0.1
)

print("\n")
print("="*70)
print("ACTIVITY WINNERS")
print("="*70)

for activity in ACTIVITIES:

    subset = means[
        means["activity"] == activity
    ]

    if len(subset) == 0:
        continue

    winner = subset.loc[
        subset["activity_score"].idxmax()
    ]

    print(
        f"{activity.upper():10s} -> "
        f"{winner['person']} "
        f"(Score = {winner['activity_score']:.2f})"
    )

print("\nAnalysis Complete!")