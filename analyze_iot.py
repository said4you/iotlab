import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# === Config ===
file = "thingspeak_12397.csv"
time_col = "created_at"
value_col = "field2"   # Temperature (F)
# ===============

# Load data
df = pd.read_csv(file)
df[time_col] = pd.to_datetime(df[time_col])
df = df.sort_values(time_col).reset_index(drop=True)

# Convert field to numeric
df[value_col] = pd.to_numeric(df[value_col], errors='coerce')

# Interpolate missing values
df[value_col] = df[value_col].interpolate()

# -------- IQR METHOD ----------
Q1 = df[value_col].quantile(0.25)
Q3 = df[value_col].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df["anomaly_IQR"] = (df[value_col] < lower) | (df[value_col] > upper)

# -------- Isolation Forest -----
model = IsolationForest(contamination=0.01, random_state=42)
df["anomaly_IF"] = model.fit_predict(df[[value_col]])
df["anomaly_IF"] = df["anomaly_IF"].map({-1: True, 1: False})

# -------- Plot anomalies -------
plt.figure(figsize=(12,4))
plt.plot(df[time_col], df[value_col], label="Temperature (F)")

# Mark anomalies
plt.scatter(df[df["anomaly_IQR"]][time_col],
            df[df["anomaly_IQR"]][value_col],
            color="red", label="IQR Anomalies", s=20)

plt.scatter(df[df["anomaly_IF"]][time_col],
            df[df["anomaly_IF"]][value_col],
            marker="x", s=40, label="IF Anomalies")

plt.title("Temperature with Anomalies (ThingSpeak)")
plt.xlabel("Time")
plt.ylabel("Temperature (F)")
plt.legend()
plt.tight_layout()
plt.savefig("anomaly_result.png", dpi=150)
plt.close()

# Print summary
print(" IQR anomalies:", df["anomaly_IQR"].sum())
print(" IsolationForest anomalies:", df["anomaly_IF"].sum())

df.to_csv("thingspeak_12397_annotated.csv", index=False)
print(" Saved annotated data: thingspeak_12397_annotated.csv")
print(" Saved plot: anomaly_result.png")
