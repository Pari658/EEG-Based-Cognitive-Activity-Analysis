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

        attention = df["attention"].mean()
        meditation = df["meditation"].mean()

        cognitive_score = (
            0.5 * attention +
            0.3 * beta +
            0.2 * gamma
        )

        results.append({
            "person": person,
            "activity": activity,
            "attention": attention,
            "meditation": meditation,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "score": cognitive_score
        })

means = pd.DataFrame(results)

# ==========================================
# GRAPH 1 : ATTENTION
# ==========================================

pivot = means.pivot(
    index="activity",
    columns="person",
    values="attention"
)

pivot.plot(kind="bar", figsize=(10,5))
plt.title("Attention Comparison")
plt.ylabel("Attention")
plt.tight_layout()
plt.show()

# ==========================================
# GRAPH 2 : MEDITATION
# ==========================================

pivot = means.pivot(
    index="activity",
    columns="person",
    values="meditation"
)

pivot.plot(kind="bar", figsize=(10,5))
plt.title("Meditation Comparison")
plt.ylabel("Meditation")
plt.tight_layout()
plt.show()

# ==========================================
# GRAPH 3 : BRAINWAVES
# ==========================================

brainwave_avg = means.groupby("activity")[
    ["alpha","beta","gamma"]
].mean()

brainwave_avg.plot(
    kind="bar",
    figsize=(10,5)
)

plt.title("Average Brainwave Power")
plt.ylabel("Power")
plt.tight_layout()
plt.show()

# ==========================================
# GRAPH 4 : COGNITIVE SCORE
# ==========================================

pivot = means.pivot(
    index="activity",
    columns="person",
    values="score"
)

pivot.plot(kind="bar", figsize=(10,5))
plt.title("Overall Cognitive Score")
plt.ylabel("Score")
plt.tight_layout()
plt.show()

# ==========================================
# GRAPH 5 : HEATMAP
# ==========================================

import seaborn as sns

heat = means.pivot(
    index="person",
    columns="activity",
    values="score"
)

plt.figure(figsize=(8,5))
sns.heatmap(
    heat,
    annot=True,
    cmap="YlGnBu"
)
plt.title("Cognitive Score Heatmap")
plt.show()

# ==========================================
# RESULTS
# ==========================================

print("\n" + "="*60)
print("TOP PERFORMER IN EACH ACTIVITY")
print("="*60)

for activity in ACTIVITIES:

    sub = means[means["activity"] == activity]

    if len(sub) == 0:
        continue

    best = sub.loc[sub["score"].idxmax()]

    print(
        f"{activity.upper():10s} "
        f"→ {best['person'].capitalize()} "
        f"(Score = {best['score']:.2f})"
    )

print("\n" + "="*60)
print("HIGHEST ATTENTION")
print("="*60)

best = means.loc[means["attention"].idxmax()]
print(
    f"{best['person'].capitalize()} during "
    f"{best['activity']} "
    f"({best['attention']:.2f})"
)

print("\n" + "="*60)
print("HIGHEST MEDITATION")
print("="*60)

best = means.loc[means["meditation"].idxmax()]
print(
    f"{best['person'].capitalize()} during "
    f"{best['activity']} "
    f"({best['meditation']:.2f})"
)

print("\n" + "="*60)
print("HIGHEST ALPHA")
print("="*60)

best = means.loc[means["alpha"].idxmax()]
print(
    f"{best['person'].capitalize()} during "
    f"{best['activity']} "
    f"({best['alpha']:.2f})"
)

print("\n" + "="*60)
print("HIGHEST BETA")
print("="*60)

best = means.loc[means["beta"].idxmax()]
print(
    f"{best['person'].capitalize()} during "
    f"{best['activity']} "
    f"({best['beta']:.2f})"
)

print("\n" + "="*60)
print("HIGHEST GAMMA")
print("="*60)

best = means.loc[means["gamma"].idxmax()]
print(
    f"{best['person'].capitalize()} during "
    f"{best['activity']} "
    f"({best['gamma']:.2f})"
)

print("\n" + "="*60)