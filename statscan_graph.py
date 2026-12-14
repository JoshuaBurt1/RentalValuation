import csv
import glob
import re
import matplotlib.pyplot as plt
import pandas as pd

# 1. Locate and parse all 7 Statistics Canada CSV files
files = sorted(glob.glob("4610009201-eng_*.csv"))
records = []

for filepath in files:
  with open(filepath, "r", encoding="utf-8-sig") as f:
    rows = list(csv.reader(f))

  # Extract metadata and data rows from StatCan header layout
  unit_type = rows[8][1].strip()  # e.g., "House - 2 bedrooms"
  estimates_row = rows[
      9
  ]  # "Average asking rent" vs "Average paid rent 2"
  quarters_row = rows[10]  # "Q1 2019" ... "Q2 2026"
  values_row = rows[12]  # Geography + dollar figures
  geography = values_row[0].strip()

  current_estimate = ""
  for col_idx in range(1, len(quarters_row)):
    if col_idx < len(estimates_row) and estimates_row[col_idx].strip():
      # Remove trailing footnote numbers (e.g., "Average paid rent 2" -> "Average paid rent")
      current_estimate = re.sub(r"\s+\d+$", "", estimates_row[col_idx].strip())

    quarter = quarters_row[col_idx].strip()
    raw_val = values_row[col_idx].strip() if col_idx < len(values_row) else ""

    # Clean commas and StatCan quality flags (e.g., "2,860E" -> 2860.0, ".." -> None)
    cleaned_val = re.sub(r"[,A-Za-z]", "", raw_val)
    try:
      price = float(cleaned_val) if cleaned_val not in ("", "..") else None
    except ValueError:
      price = None

    records.append({
        "Geography": geography,
        "Rental_Unit_Type": unit_type,
        "Estimate_Type": current_estimate,
        "Quarter": quarter,
        "Price": price,
    })

# 2. Save combined dataset to a single tidy CSV
combined_df = pd.DataFrame(records)
combined_df.to_csv("combined_toronto_rent.csv", index=False)
print(f"Saved combined_toronto_rent.csv ({len(combined_df)} rows)")

# 3. Plot line graphs for Average Asking Rent and Average Paid Rent
fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

for ax, est_type in zip(axes, ["Average asking rent", "Average paid rent"]):
  subset = combined_df[combined_df["Estimate_Type"] == est_type]
  for unit_type, grp in subset.groupby("Rental_Unit_Type", sort=False):
    if grp["Price"].notna().any():
      ax.plot(
          grp["Quarter"],
          grp["Price"],
          marker="o",
          markersize=4,
          linewidth=2,
          label=unit_type,
      )
  ax.set_title(
      f"Toronto CMA — {est_type} (Q1 2019 – Q2 2026)",
      fontsize=13,
      fontweight="bold",
  )
  ax.set_ylabel("Rent ($ CAD)", fontsize=11)
  ax.grid(True, linestyle="--", alpha=0.5)
  ax.legend(title="Rental Unit Type", bbox_to_anchor=(1.01, 1), loc="upper left")

plt.xticks(rotation=45, ha="right")
plt.xlabel("Quarter", fontsize=11)
plt.tight_layout()
plt.savefig("toronto_rent_trends.png", dpi=150)
plt.show()