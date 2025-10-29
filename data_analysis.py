"""
Data Analysis for Common Voice Dataset

Analyzes gender distribution in the validated.tsv and other.tsv files.
"""

import pandas as pd
import os


def analyze_gender_distribution(tsv_file):
    """
    Analyze gender distribution in a TSV file.
    
    Args:
        tsv_file (str): Path to the TSV file
        
    Returns:
        dict: Gender statistics
    """
    df = pd.read_csv(tsv_file, sep='\t')
    
    total_samples = len(df)
    gender_counts = df['gender'].value_counts()
    gender_percentages = (df['gender'].value_counts(normalize=True) * 100).round(2)
    
    # Count entries with missing gender data
    missing_gender = df['gender'].isna().sum() + (df['gender'] == '').sum()
    
    return {
        'file': os.path.basename(tsv_file),
        'total_samples': total_samples,
        'gender_counts': gender_counts,
        'gender_percentages': gender_percentages,
        'missing_gender': missing_gender
    }


def main():
    dataset_path = '/Users/gabriellam/Desktop/mlp-gender-detection-from-speech/datasets/cv-corpus-22.0-delta-2025-06-20/en/'
    
    files_to_analyze = ['validated.tsv', 'other.tsv']
    
    print("=" * 70)
    print("COMMON VOICE DATASET - GENDER DISTRIBUTION ANALYSIS")
    print("=" * 70)
    
    all_results = {}
    
    for filename in files_to_analyze:
        file_path = os.path.join(dataset_path, filename)
        
        if not os.path.exists(file_path):
            print(f"\n❌ File not found: {file_path}")
            continue
        
        print(f"\n📊 Analyzing: {filename}")
        print("-" * 70)
        
        results = analyze_gender_distribution(file_path)
        all_results[filename] = results
        
        print(f"Total samples: {results['total_samples']:,}")
        print(f"Missing gender data: {results['missing_gender']:,}")
        print(f"\nGender Distribution:")
        
        for gender, count in results['gender_counts'].items():
            if gender == '' or pd.isna(gender):
                gender_label = "[EMPTY/MISSING]"
            else:
                gender_label = gender
            
            percentage = results['gender_percentages'][gender]
            bar_length = int(percentage / 2)
            bar = '█' * bar_length
            print(f"  {gender_label:25} {count:6,}  ({percentage:5.2f}%) {bar}")
    
    # Combined summary
    print("\n" + "=" * 70)
    print("COMBINED SUMMARY")
    print("=" * 70)
    
    total_all = sum(r['total_samples'] for r in all_results.values())
    print(f"\nTotal samples across all files: {total_all:,}")
    
    # Combine gender counts from all files
    combined_counts = pd.Series()
    for results in all_results.values():
        combined_counts = combined_counts.add(results['gender_counts'], fill_value=0).astype(int)
    
    combined_percentages = (combined_counts / total_all * 100).round(2)
    
    total_missing_combined = sum(r['missing_gender'] for r in all_results.values())
    missing_percentage = (total_missing_combined / total_all * 100).round(2)
    
    print("\nCombined Gender Distribution:")
    for gender, count in combined_counts.items():
        if gender == '' or pd.isna(gender):
            gender_label = "[EMPTY/MISSING]"
        else:
            gender_label = gender
        
        percentage = combined_percentages[gender]
        bar_length = int(percentage / 2)
        bar = '█' * bar_length
        print(f"  {gender_label:25} {count:6,}  ({percentage:5.2f}%) {bar}")
    
    print(f"  {'[NO GENDER DATA]':25} {total_missing_combined:6,}  ({missing_percentage:5.2f}%)")


if __name__ == "__main__":
    main()
