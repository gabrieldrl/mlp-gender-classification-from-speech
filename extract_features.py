"""
Extract MFCC Features from Audio

Reads a TSV file with audio paths and gender labels, extracts MFCC features,
and saves to HDF5 format for model training.

Usage:
    python extract_features.py train_set.tsv
    python extract_features.py test_set.tsv
    python extract_features.py eval_set.tsv
"""

import pandas as pd
import librosa
import numpy as np
import h5py
import os
import sys
from pathlib import Path


def extract_mfcc_features(audio_path, n_mfcc=13, duration=2.0, target_frames=40):
    """
    Extract MFCC features from an audio file.
    
    Args:
        audio_path (str): Path to audio file
        n_mfcc (int): Number of MFCC coefficients
        duration (float): Duration in seconds to extract
        target_frames (int): Target number of time frames (columns)
        
    Returns:
        np.ndarray: MFCC feature matrix of shape (n_mfcc, target_frames)
    """
    try:
        audio, sr = librosa.load(audio_path, sr=None, duration=duration)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        
        # Pad or trim to target shape
        if mfcc.shape[1] < target_frames:
            # Pad with zeros
            pad_width = ((0, 0), (0, target_frames - mfcc.shape[1]))
            mfcc = np.pad(mfcc, pad_width, mode='constant', constant_values=0)
        elif mfcc.shape[1] > target_frames:
            # Trim to first target_frames
            mfcc = mfcc[:, :target_frames]
        
        return mfcc
    except Exception as e:
        print(f"  Error loading {audio_path}: {e}")
        return None


def extract_features_from_tsv(tsv_filename):
    """
    Extract MFCC features from all audio files in a TSV dataset.
    
    Args:
        tsv_filename (str): Name of TSV file (e.g., 'train_set.tsv')
    """
    project_root = '/Users/gabriellam/Desktop/mlp-gender-detection-from-speech/'
    dataset_root = os.path.join(project_root, 'datasets/cv-corpus-22.0-delta-2025-06-20/en/')
    augmented_dir = os.path.join(project_root, 'datasets/augmented/')
    
    # Create augmented directory if it doesn't exist
    os.makedirs(augmented_dir, exist_ok=True)
    
    # Read TSV file
    tsv_path = os.path.join(project_root, tsv_filename)
    if not os.path.exists(tsv_path):
        print(f"❌ File not found: {tsv_path}")
        return
    
    df = pd.read_csv(tsv_path, sep='\t')
    print(f"Loading {tsv_filename}: {len(df)} samples")
    
    # Output HDF5 file
    output_name = tsv_filename.replace('.tsv', '.h5')
    output_path = os.path.join(augmented_dir, output_name)
    
    # Extract features and save to HDF5
    with h5py.File(output_path, 'w') as hf:
        # Create datasets for features and labels
        features_group = hf.create_group('features')
        labels = hf.create_dataset('labels', shape=(len(df),), dtype='S20')
        client_ids = hf.create_dataset('client_ids', shape=(len(df),), dtype='S100')
        
        print(f"Extracting MFCC features...")
        
        for idx, row in df.iterrows():
            audio_filename = row['path']
            audio_path = os.path.join(dataset_root, 'clips', audio_filename)
            gender = row['gender']
            client_id = row['client_id']
            
            # Extract MFCC
            mfcc = extract_mfcc_features(audio_path)
            
            if mfcc is not None:
                # Store in HDF5
                features_group.create_dataset(
                    f'sample_{idx:06d}',
                    data=mfcc,
                    compression='gzip'
                )
                labels[idx] = gender.encode('utf-8')
                client_ids[idx] = client_id.encode('utf-8')
                
                if (idx + 1) % 100 == 0:
                    print(f"  Processed {idx + 1}/{len(df)} samples")
            else:
                print(f"  Skipped sample {idx}: {audio_filename}")
        
        # Store metadata
        hf.attrs['n_samples'] = len(df)
        hf.attrs['n_mfcc'] = 13
        hf.attrs['gender_distribution'] = str(df['gender'].value_counts().to_dict())
    
    print(f"\n✓ Features saved to: {output_path}")
    print(f"  Total samples: {len(df)}")
    print(f"  Gender distribution: {dict(df['gender'].value_counts())}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_features.py <tsv_filename>")
        print("Examples:")
        print("  python extract_features.py train_set.tsv")
        print("  python extract_features.py test_set.tsv")
        print("  python extract_features.py eval_set.tsv")
        sys.exit(1)
    
    tsv_filename = sys.argv[1]
    extract_features_from_tsv(tsv_filename)


if __name__ == "__main__":
    main()
