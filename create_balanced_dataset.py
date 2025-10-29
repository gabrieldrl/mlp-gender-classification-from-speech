"""
Create Balanced Dataset

Reads validated.tsv and other.tsv, filters for male_masculine and female_feminine,
balances them to have equal counts, and outputs to balanced_dataset.tsv.
"""

import pandas as pd
import os


def create_balanced_dataset():
    dataset_path = '/Users/gabriellam/Desktop/mlp-gender-detection-from-speech/datasets/cv-corpus-22.0-delta-2025-06-20/en/'
    output_path = '/Users/gabriellam/Desktop/mlp-gender-detection-from-speech/'
    
    files_to_load = ['validated.tsv', 'other.tsv']
    
    dfs = []
    print("Loading datasets...")
    
    for filename in files_to_load:
        file_path = os.path.join(dataset_path, filename)
        df = pd.read_csv(file_path, sep='\t')
        dfs.append(df)
        print(f"  ✓ Loaded {filename}: {len(df)} samples")
    
    # Combine all data
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal combined samples: {len(combined_df):,}")
    
    # Filter for only male and female
    mask = combined_df['gender'].isin(['male_masculine', 'female_feminine'])
    filtered_df = combined_df[mask].copy()
    
    print(f"Samples with male/female labels: {len(filtered_df):,}")
    print(f"\nBefore balancing:")
    print(filtered_df['gender'].value_counts())
    
    # Get counts
    male_df = filtered_df[filtered_df['gender'] == 'male_masculine']
    female_df = filtered_df[filtered_df['gender'] == 'female_feminine']
    
    # Balance to smaller group
    min_count = min(len(male_df), len(female_df))
    
    print(f"\nBalancing to {min_count} samples per gender...")
    
    male_balanced = male_df.sample(n=min_count, random_state=42)
    female_balanced = female_df.sample(n=min_count, random_state=42)
    
    # Combine and shuffle
    balanced_df = pd.concat([male_balanced, female_balanced], ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Keep only relevant columns
    balanced_df = balanced_df[['client_id', 'path', 'gender']]
    
    # Save to TSV
    output_file = os.path.join(output_path, 'balanced_dataset.tsv')
    balanced_df.to_csv(output_file, sep='\t', index=False)
    
    print(f"\n✓ Balanced dataset created: {output_file}")
    print(f"Final count: {len(balanced_df):,} samples")
    print(f"\nFinal distribution:")
    print(balanced_df['gender'].value_counts())
    print(f"\nFirst few rows:")
    print(balanced_df.head(10))


if __name__ == "__main__":
    create_balanced_dataset()
