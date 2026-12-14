import pandas as pd

df = pd.read_csv("Dec26_total_cleaned.csv")

# Find all (row_index, column_name) pairs where the value is missing
missing = df.isna().stack()
incomplete_cells = missing[missing].index

for row_idx, col_name in incomplete_cells:
  # Note: row_idx + 2 matches the exact line number in Excel/a text editor (1-based index + header row)
  print(f"Row {row_idx} (CSV line {row_idx + 2}) | Column: '{col_name}'")