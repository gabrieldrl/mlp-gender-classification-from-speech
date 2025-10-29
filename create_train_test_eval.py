"""
Create Train, Test, and Eval Sets

Reads balanced_dataset.tsv and splits into train (60%), test (20%), and eval (20%) sets.
"""

import pandas as pd
import os
from sklearn.model_selection import train_test_split


def create_train_test_eval():
    input_path = '/Users/gabriellam/Desktop/mlp-gender-detection-from-speech/'
    
    # Load balanced dataset
    balanced_file = os.path.join(input_path, 'balanced_dataset.tsv')
    df = pd.read_csv(balanced_file, sep='\t')
    
    print(f"Loading balanced dataset: {len(df):,} samples")
    print(f"Gender distribution:")
    print(df['gender'].value_counts())
    
    # First split: 60% train, 40% temp (test + eval)
    train_df, temp_df = train_test_split(
        df, 
        test_size=0.4, 
        random_state=42,
        stratify=df['gender']
    )
    
    # Second split: split temp 50/50 into test and eval
    test_df, eval_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=42,
        stratify=temp_df['gender']
    )
    
    # Save files
    train_file = os.path.join(input_path, 'train_set.tsv')
    test_file = os.path.join(input_path, 'test_set.tsv')
    eval_file = os.path.join(input_path, 'eval_set.tsv')
    
    train_df.to_csv(train_file, sep='\t', index=False)
    test_df.to_csv(test_file, sep='\t', index=False)
    eval_df.to_csv(eval_file, sep='\t', index=False)
    
    print(f"\n✓ Train set created: {len(train_df):,} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Gender distribution: {dict(train_df['gender'].value_counts())}")
    
    print(f"\n✓ Test set created: {len(test_df):,} samples ({len(test_df)/len(df)*100:.1f}%)")
    print(f"  Gender distribution: {dict(test_df['gender'].value_counts())}")
    
    print(f"\n✓ Eval set created: {len(eval_df):,} samples ({len(eval_df)/len(df)*100:.1f}%)")
    print(f"  Gender distribution: {dict(eval_df['gender'].value_counts())}")
    
    print(f"\n✓ Files saved:")
    print(f"  - {train_file}")
    print(f"  - {test_file}")
    print(f"  - {eval_file}")


if __name__ == "__main__":
    create_train_test_eval()
