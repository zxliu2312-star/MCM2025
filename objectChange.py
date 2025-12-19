import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. Load wide-format program table (robust encoding)
# =========================
CSV_PATH = "2025_Problem_C_Data/summerOly_programs.csv"

df = pd.read_csv(
    CSV_PATH,
    encoding="latin1",     # <<< 关键
    engine="python"        # <<< 更宽容
)

print("Data loaded successfully")

# =========================
# 2. Extract 'Total events' row
# =========================
total_events = df[df["Sport"] == "Total events"]

if total_events.empty:
    raise RuntimeError("Row 'Total events' not found.")

# =========================
# 3. Select Olympic years (columns, not rows!)
# =========================
years = ["2012", "2016", "2020", "2024"]

values = (
    total_events[years]
    .apply(pd.to_numeric, errors="coerce")
    .iloc[0]
)

result = pd.DataFrame({
    "Year": [int(y) for y in years],
    "Total_Events": values.values
})

print(result)

# =========================
# 4. Plot line chart
# =========================
plt.figure(figsize=(8, 5))

plt.plot(
    result["Year"],
    result["Total_Events"],
    marker="o",
    linewidth=2
)

plt.xlabel("Olympic Year")
plt.ylabel("Number of Events")
plt.title("Changes in Olympic Events (2012–2024)")

plt.grid(True)
plt.tight_layout()

plt.savefig("events_trend_2012_2024.png", dpi=300)
plt.show()

print("Figure saved as events_trend_2012_2024.png")
