import csv
import glob
import math
import re
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd

# 1. Locate and parse all 7 Statistics Canada CSV files
files = sorted(glob.glob(r"statsCan\4610009201-eng_*.csv"))
records = []

for filepath in files:
  with open(filepath, "r", encoding="utf-8-sig") as f:
    rows = list(csv.reader(f))

  unit_type = rows[8][1].strip()
  estimates_row = rows[9]
  quarters_row = rows[10]
  values_row = rows[12]
  geography = values_row[0].strip()

  current_estimate = ""
  for col_idx in range(1, len(quarters_row)):
    if col_idx < len(estimates_row) and estimates_row[col_idx].strip():
      current_estimate = re.sub(r"\s+\d+$", "", estimates_row[col_idx].strip())

    quarter = quarters_row[col_idx].strip()
    raw_val = values_row[col_idx].strip() if col_idx < len(values_row) else ""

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

# Filter strictly to Average asking rent
asking_df = combined_df[combined_df["Estimate_Type"] == "Average asking rent"]
unit_groups = [
    (unit_type, grp.reset_index(drop=True))
    for unit_type, grp in asking_df.groupby("Rental_Unit_Type", sort=False)
    if grp["Price"].notna().any()
]
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def shade_slopes(ax, prices, inc_color="#f8d7da", dec_color="#b4c7dc"):
  """Shade background intervals based on quarter-over-quarter slope direction."""
  for i in range(len(prices) - 1):
    p1, p2 = prices.iloc[i], prices.iloc[i + 1]
    if pd.notna(p1) and pd.notna(p2):
      if p2 < p1:
        ax.axvspan(i, i + 1, color=dec_color, alpha=0.45, lw=0, zorder=0)
      elif p2 > p1:
        ax.axvspan(i, i + 1, color=inc_color, alpha=0.45, lw=0, zorder=0)


# ==========================================
# PAGE 1: Combined Graph with Market Slope Shading
# ==========================================
fig1, ax1 = plt.subplots(figsize=(15, 7))

# Compute overall mean across unit types per quarter to highlight general market trend
market_avg = asking_df.groupby("Quarter", sort=False)["Price"].mean()
shade_slopes(ax1, market_avg)

for idx, (unit_type, grp) in enumerate(unit_groups):
  ax1.plot(
      range(len(grp)),
      grp["Price"],
      marker="o",
      markersize=4,
      linewidth=2,
      color=colors[idx % len(colors)],
      label=unit_type,
      zorder=3,
  )

# Set x-ticks cleanly
quarters_list = unit_groups[0][1]["Quarter"].tolist()
ax1.set_xticks(range(len(quarters_list)))
ax1.set_xticklabels(quarters_list, rotation=45, ha="right")
ax1.set_xlim(0, len(quarters_list) - 1)

# Calculate overall peak-to-latest rate of change for the market average
peak_idx = market_avg.idxmax()
peak_pos = quarters_list.index(peak_idx)
peak_val = market_avg.iloc[peak_pos]
latest_val = market_avg.iloc[-1]
n_quarters_down = (len(quarters_list) - 1) - peak_pos
pct_drop = ((latest_val - peak_val) / peak_val) * 100
qoq_avg_rate = pct_drop / n_quarters_down if n_quarters_down > 0 else 0

summary_text = (
    f"Market Avg Trend ({peak_idx} Peak → {quarters_list[-1]}):\n"
    f"• Total Change: {pct_drop:+.1f}% (${peak_val:,.0f} → ${latest_val:,.0f})\n"
    f"• Avg Rate of Change: {qoq_avg_rate:+.2f}% / quarter"
)
ax1.text(
    0.015,
    0.96,
    summary_text,
    transform=ax1.transAxes,
    fontsize=9.5,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round,pad=0.5",
        facecolor="white",
        edgecolor="#adb5bd",
        alpha=0.92,
    ),
    zorder=5,
)

# Combine line legend + background shading legend
handles, labels = ax1.get_legend_handles_labels()
handles.extend([
    Patch(
        facecolor="#b4c7dc",
        edgecolor="none",
        alpha=0.7,
        label="Decreasing Market Avg Slope",
    ),
    Patch(
        facecolor="#f8d7da",
        edgecolor="none",
        alpha=0.7,
        label="Increasing Market Avg Slope",
    ),
])

ax1.set_title(
    "Toronto CMA — Average Asking Rent: All Unit Types Combined (Q1 2019 – Q2"
    " 2026)",
    fontsize=13,
    fontweight="bold",
)
ax1.set_ylabel("Rent ($ CAD)", fontsize=11)
ax1.set_xlabel("Quarter", fontsize=11)
ax1.grid(True, linestyle="--", alpha=0.45, zorder=1)
ax1.legend(
    handles=handles,
    title="Unit Type & Slope Regime",
    bbox_to_anchor=(1.01, 1),
    loc="upper left",
)

plt.tight_layout()
plt.savefig("page1_combined_asking_rent.png", dpi=150, bbox_inches="tight")

# ==========================================
# PAGE 2: Separate Categories + Slope Shading & QoQ Rate of Change
# ==========================================
n_units = len(unit_groups)
n_cols = 2
n_rows = math.ceil(n_units / n_cols)

fig2, axes = plt.subplots(n_rows, n_cols, figsize=(21, 4.8 * n_rows))
axes_flat = axes.flatten()

for idx, (unit_type, grp) in enumerate(unit_groups):
  ax = axes_flat[idx]
  color = colors[idx % len(colors)]
  x_vals = range(len(grp))

  # 1. Background slope highlighting
  shade_slopes(ax, grp["Price"])

  # 2. Primary axis: Asking Rent ($)
  ax.plot(
      x_vals,
      grp["Price"],
      marker="o",
      markersize=4,
      linewidth=2.2,
      color=color,
      label="Asking Rent ($)",
      zorder=3,
  )

  # 3. Secondary axis: Quarter-over-Quarter % Rate of Change
  qoq_pct = grp["Price"].pct_change() * 100
  ax_roc = ax.twinx()
  bar_colors = [
      "#b4c7dc" if (pd.notna(v) and v < 0) else "#dc3545" for v in qoq_pct
  ]
  ax_roc.bar(
      x_vals,
      qoq_pct,
      color=bar_colors,
      alpha=0.55,
      edgecolor="#6c859c",
      linewidth=0.4,
      width=0.55,
      zorder=2,
  )
  ax_roc.axhline(0, color="#6c757d", linewidth=0.8, linestyle=":")
  ax_roc.set_ylabel("QoQ Change (%)", fontsize=8.5, color="#495057")
  ax_roc.tick_params(axis="y", labelsize=8, colors="#495057")

  # Keep QoQ bars visually compact in the lower/middle area so they don't crowd the price line
  max_abs_roc = max(abs(qoq_pct.min()), abs(qoq_pct.max()), 5)
  ax_roc.set_ylim(-max_abs_roc * 1.4, max_abs_roc * 1.8)

  # 4. Peak-to-latest downtrend callout badge per category
  valid_prices = grp.dropna(subset=["Price"])
  peak_row = valid_prices.loc[valid_prices["Price"].idxmax()]
  latest_row = valid_prices.iloc[-1]
  peak_i = peak_row.name
  latest_i = latest_row.name
  q_span = latest_i - peak_i

  if q_span > 0:
    cat_pct = (
        (latest_row["Price"] - peak_row["Price"]) / peak_row["Price"]
    ) * 100
    cat_rate = cat_pct / q_span
    badge = (
        f"Peak ({peak_row['Quarter']}) → {latest_row['Quarter']}:\n"
        f"{cat_pct:+.1f}% total ({cat_rate:+.2f}% / qtr)"
    )
  else:
    badge = f"Latest ({latest_row['Quarter']}): ${latest_row['Price']:,.0f}"

  ax.text(
      0.02,
      0.94,
      badge,
      transform=ax.transAxes,
      fontsize=8.5,
      verticalalignment="top",
      bbox=dict(
          boxstyle="round,pad=0.35",
          facecolor="white",
          edgecolor="#ced4da",
          alpha=0.9,
      ),
      zorder=5,
  )

  ax.set_title(unit_type, fontsize=12, fontweight="bold", pad=10)
  ax.set_ylabel("Rent ($ CAD)", fontsize=10)
  ax.grid(True, linestyle="--", alpha=0.4, zorder=1)
  ax.set_xlim(-0.5, len(grp) - 0.5)
  ax.set_xticks(x_vals)
  ax.set_xticklabels(grp["Quarter"], rotation=55, ha="right", fontsize=8)

# Use the empty 8th subplot slot as a clean legend for Page 2
if n_units < len(axes_flat):
  legend_ax = axes_flat[n_units]
  legend_ax.axis("off")
  legend_elements = [
      Patch(
          facecolor="#b4c7dc",
          edgecolor="#adb5bd",
          alpha=0.65,
          label="Background Blue: Decreasing Rent Slope (QoQ < 0%)",
      ),
      Patch(
          facecolor="#f8d7da",
          edgecolor="#adb5bd",
          alpha=0.65,
          label="Background Red: Increasing Rent Slope (QoQ > 0%)",
      ),
      Patch(
          facecolor="#b4c7dc",
          edgecolor="#6c859c",
          alpha=0.65,
          label="Blue Bars (Right Axis): Negative QoQ % Rate of Change",
      ),
      Patch(
          facecolor="#dc3545",
          alpha=0.55,
          label="Red Bars (Right Axis): Positive QoQ % Rate of Change",
      ),
  ]
  legend_ax.legend(
      handles=legend_elements,
      loc="center",
      fontsize=10.5,
      title="Chart Legend — Slope & Rate of Change",
      title_fontsize=12,
      frameon=True,
      facecolor="#f8f9fa",
      edgecolor="#adb5bd",
  )

for empty_idx in range(n_units + 1, len(axes_flat)):
  axes_flat[empty_idx].set_visible(False)

fig2.suptitle(
    "Toronto CMA — Average Asking Rent & Rate of Change by Unit Type (Q1 2019 –"
    " Q2 2026)",
    fontsize=15,
    fontweight="bold",
    y=0.98,
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig2.subplots_adjust(hspace=0.58, wspace=0.22)

plt.savefig("page2_separate_asking_rent.png", dpi=150, bbox_inches="tight")

print("Saved page1_combined_asking_rent.png and page2_separate_asking_rent.png")
plt.show()