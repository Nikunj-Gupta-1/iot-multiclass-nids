import os
import pandas as pd
import numpy as np
from pathlib import Path
import sys


DATASET_ROOT = "CIC-IoT-DIAD2024"  # ← CHANGE THIS TO DATA PATH

# Number of samples to take from EACH category
SAMPLES_PER_CATEGORY = 50000

# Output file
OUTPUT_CSV = "consolidated_cic_dataset_multiclass.csv"

CATEGORY_MAPPING = {
    "Benign": "Normal",
    "BruteForce": "Brute Force",
    "DDos": "DDoS",
    "DoS": "DoS",
    "Mirai": "Spoofing",
    "Recon": "Reconnaissance",
    "Spoofing": "Spoofing",
    "Web-Based": "Web-based",
}

# HELPER FUNCTIONS

def get_all_csv_files(root_path):
    files_by_category = {}
    root = Path(root_path)

    print(f"\n[INFO] Scanning directory: {root_path}")

    if not root.exists():
        print(f"[ERROR] Directory does not exist: {root_path}")
        return files_by_category

    # Get all CSV files recursively
    csv_files = list(root.rglob("*.csv"))

    if not csv_files:
        print(f"[ERROR] No CSV files found in {root_path}")
        return files_by_category

    print(f"[INFO] Found {len(csv_files)} CSV files total\n")


    for csv_file in csv_files:
        # Get the top-level folder name (first directory after root)
        relative_path = csv_file.relative_to(root)
        top_folder = relative_path.parts[0]  # First directory

        # Map to category
        category = CATEGORY_MAPPING.get(top_folder, None)

        if category is None:
            print(f"[WARNING] Unknown category folder: {top_folder}")
            print(f"          File: {csv_file}")
            continue

        if category not in files_by_category:
            files_by_category[category] = []

        files_by_category[category].append(str(csv_file))

    
    print(f"[INFO] Files organized by category:")
    for category in sorted(files_by_category.keys()):
        print(f"  {category}: {len(files_by_category[category])} file(s)")

    return files_by_category


def load_and_sample_category(file_list, category_name, samples_per_category):
    print(f"\n[LOADING] {category_name}...")

    dfs = []
    total_rows = 0
    failed_files = 0

    for file_path in file_list:
        try:
            # Try to read CSV
            try:
                df = pd.read_csv(file_path)
            except UnicodeDecodeError:
                print(f"  [INFO] UTF-8 failed for {Path(file_path).name}, trying latin-1...")
                df = pd.read_csv(file_path, encoding='latin-1')
            except Exception as e:
                print(f"  [ERROR] Could not read {Path(file_path).name}: {str(e)}")
                failed_files += 1
                continue

            if df.empty:
                print(f"  [WARNING] Empty file: {Path(file_path).name}")
                continue

            total_rows += len(df)
            dfs.append(df)
            print(f"  ✓ {Path(file_path).name}: {len(df)} rows")

        except Exception as e:
            print(f"  [ERROR] Unexpected error reading {Path(file_path).name}: {str(e)}")
            failed_files += 1
            continue

    if not dfs:
        print(f"[ERROR] No valid data found for {category_name}")
        if failed_files > 0:
            print(f"[ERROR] {failed_files} files failed to load")
        return None

    # Concatenate all dataframes
    print(f"  → Total rows before sampling: {total_rows}")
    combined_df = pd.concat(dfs, ignore_index=True)

    # Remove duplicates
    before_dedup = len(combined_df)
    combined_df = combined_df.drop_duplicates()
    after_dedup = len(combined_df)
    if before_dedup > after_dedup:
        print(f"  → Removed {before_dedup - after_dedup} duplicate rows")

    # Sample data
    if len(combined_df) > samples_per_category:
        combined_df = combined_df.sample(n=samples_per_category, random_state=42)
        print(f"  → After sampling to {samples_per_category}: {len(combined_df)} rows")

    # Add labels 
    combined_df['Label'] = category_name

    return combined_df


def consolidate_dataset(root_path, output_csv, samples_per_category):

    print("="*80)
    print("CIC IoT-DIAD 2024 DATASET CONSOLIDATION")
    print("="*80)

    # Step 1: Find all CSV files
    files_by_category = get_all_csv_files(root_path)

    if not files_by_category:
        print("[ERROR] No files could be organized. Exiting.")
        return False

    # Step 2: Load and process each category
    all_dfs = []

    for category in sorted(files_by_category.keys()):
        df = load_and_sample_category(
            files_by_category[category],
            category,
            samples_per_category
        )

        if df is not None:
            all_dfs.append(df)

    if not all_dfs:
        print("\n[ERROR] Could not process any categories. Exiting.")
        return False

    # Step 3: Combine all categories
    print(f"\n\n[CONSOLIDATING] Combining all categories...")
    final_df = pd.concat(all_dfs, ignore_index=True)

    print(f"\n[INFO] Final consolidated dataset shape: {final_df.shape}")
    print(f"[INFO] Rows: {len(final_df):,}")
    print(f"[INFO] Columns: {final_df.shape[1]}")

    # Step 4: Data quality checks
    print(f"\n[INFO] Data quality checks:")

    # Check for missing values
    missing_count = final_df.isnull().sum().sum()
    if missing_count > 0:
        print(f"  ⚠ Found {missing_count} missing values")
        print(f"    Filling with median...")
        numeric_cols = final_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            final_df[col].fillna(final_df[col].median(), inplace=True)
    else:
        print(f"  ✓ No missing values")

    # Check for infinite values
    numeric_cols = final_df.select_dtypes(include=[np.number]).columns
    infinite_rows = 0
    for col in numeric_cols:
        infinite_rows += np.isinf(final_df[col]).sum()

    if infinite_rows > 0:
        print(f"  ⚠ Found {infinite_rows} infinite values")
        print(f"    Replacing with NaN...")
        final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        # Fill new NaNs with median
        for col in numeric_cols:
            final_df[col].fillna(final_df[col].median(), inplace=True)
    else:
        print(f"  ✓ No infinite values")

    # Label distribution
    print(f"\n[INFO] Label distribution:")
    label_counts = final_df['Label'].value_counts().sort_index()
    total_samples = len(final_df)
    for label, count in label_counts.items():
        pct = count / total_samples * 100
        print(f"  {label}: {count:,} ({pct:5.2f}%)")

    # Step 5: Feature info
    print(f"\n[INFO] Feature analysis:")
    numeric_features = final_df.select_dtypes(include=[np.number]).columns.tolist()
    print(f"  Numeric features: {len(numeric_features)}")

    non_numeric = final_df.select_dtypes(exclude=[np.number]).columns.tolist()
    non_numeric.remove('Label')
    if non_numeric:
        print(f"  Non-numeric features: {len(non_numeric)}")
        print(f"  Removing non-numeric columns...")
        final_df = final_df[numeric_features + ['Label']]

    print(f"  Final feature count: {len(final_df.columns) - 1}")  # -1 for Label

    # Step 6: Shuffle and save
    print(f"\n[INFO] Shuffling dataset...")
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\n[SAVING] Saving consolidated dataset...")
    print(f"  Output file: {output_csv}")
    print(f"  Shape: {final_df.shape}")

    final_df.to_csv(output_csv, index=False)
    print(f"  ✓ Successfully saved!")

    # Step 7: Show sample
    print(f"\n[INFO] First 5 rows:")
    print(final_df.head())

    print(f"\n" + "="*80)
    print(f"CONSOLIDATION COMPLETE!")
    print(f"="*80)
    print(f"\nConsolidated dataset is ready at: {output_csv}")
    print(f"\nNext step:")
    print(f"  1. Update cnn_lstm_ids_complete.py with:")
    print(f"     DATA_PATH = \"{output_csv}\"")
    print(f"     LABEL_COLUMN = \"Label\"")
    print(f"  2. Run: python cnn_lstm_ids_complete.py")

    return True


if __name__ == "__main__":

    
    if len(sys.argv) > 1:
        dataset_root = sys.argv[1]
    else:
        dataset_root = DATASET_ROOT

    # Validate path
    if not os.path.exists(dataset_root):
        print(f"[ERROR] Dataset path does not exist: {dataset_root}")
        print(f"\nUsage:")
        print(f"  python prepare_dataset_custom.py /path/to/dataset")
        print(f"\nOR edit this script and set:")
        print(f"  DATASET_ROOT = '/your/actual/path'")
        sys.exit(1)

    # Validate structure
    expected_folders = ["Benign", "BruteForce", "DDos", "DoS", "Mirai", "Recon", "Spoofing", "Web-Based"]
    found_folders = [f for f in expected_folders if os.path.exists(os.path.join(dataset_root, f))]

    if len(found_folders) < 5:
        print(f"[WARNING] Expected to find most of these folders: {expected_folders}")
        print(f"[WARNING] Found: {found_folders}")
        print(f"[WARNING] Proceeding anyway...")

    # Run consolidation
    success = consolidate_dataset(
        root_path=dataset_root,
        output_csv=OUTPUT_CSV,
        samples_per_category=SAMPLES_PER_CATEGORY
    )

    if success:
        sys.exit(0)
    else:
        sys.exit(1)
