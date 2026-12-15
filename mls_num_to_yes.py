import os
import glob
import pandas as pd

def convert_mls_to_yes_no(csv_path, output_path=None):
    df = pd.read_csv(csv_path)
    
    # Find the mls_number column regardless of capitalization/spaces
    mls_cols = [c for c in df.columns if c.strip().lower() == 'mls_number']
    if not mls_cols:
        print(f"[Skipped] 'mls_number' column not found in {csv_path}")
        return
    
    col = mls_cols[0]
    
    # Normalize strings; treat missing/blank values and 'no' as 'No', everything else as 'Yes'
    cleaned = df[col].fillna('No').astype(str).str.strip()
    is_no = cleaned.str.lower().isin(['no', '', 'nan', 'none', '0', 'false'])
    
    df[col] = is_no.map({True: 'No', False: 'Yes'})
    
    save_path = output_path or csv_path
    df.to_csv(save_path, index=False)
    print(f"[Updated] {save_path} -> {df[col].value_counts().to_dict()}")

if __name__ == "__main__":
    # Runs on all Dec26_total_cleaned*.csv files in the current directory
    csv_files = glob.glob("Dec26_total_cleaned*.csv")
    
    if not csv_files:
        print("No matching CSV files found.")
    else:
        for file_path in csv_files:
            convert_mls_to_yes_no(file_path)  # Overwrites in place; pass a new path as 2nd arg to keep originals