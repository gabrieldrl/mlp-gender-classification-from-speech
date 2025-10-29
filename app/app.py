import streamlit as st
import numpy as np
import librosa
import tensorflow as tf
from pathlib import Path
import io
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Gender Classification", layout="centered")

st.title("Gender Classification From Voice")

st.markdown("Interested in how this works? - [Read the full report here](https://gdrl.dev/projects/mlp-gender-classification-from-speech)")

st.markdown("---")

# Load model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent.parent / 'best_model_20251029_171515.keras'
    return tf.keras.models.load_model(model_path)

# Extract MFCC features
def extract_mfcc(audio_data, sr, n_mfcc=13, duration=2.0, target_frames=40):
    """Extract MFCC features from audio data."""
    # Load and trim to duration
    audio = audio_data[:int(sr * duration)]
    
    # Extract MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    
    # Pad or trim to target shape
    if mfcc.shape[1] < target_frames:
        pad_width = ((0, 0), (0, target_frames - mfcc.shape[1]))
        mfcc = np.pad(mfcc, pad_width, mode='constant', constant_values=0)
    elif mfcc.shape[1] > target_frames:
        mfcc = mfcc[:, :target_frames]
    
    return mfcc

# Main app
model = load_model()


# Tabs for upload vs record
tab1, tab2 = st.tabs(["📁 Upload File", "🎙️ Record Audio"])

audio_data = None
sr = None

with tab1:
    uploaded_file = st.file_uploader("Upload an audio file e.g. .mp3", type=['mp3', 'wav', 'ogg'])
    
    if uploaded_file is not None:
        audio_data, sr = librosa.load(io.BytesIO(uploaded_file.read()), sr=None)

with tab2:    
    try:
        from streamlit_mic_recorder import mic_recorder
        
        audio_bytes = mic_recorder(
            start_prompt="🔴 Start Recording",
            stop_prompt="⏹️ Stop Recording",
            just_once=False,
            use_container_width=False,
            format="wav"
        )
        
        if audio_bytes:
            # Extract audio bytes from dictionary
            if isinstance(audio_bytes, dict):
                audio_data_bytes = audio_bytes.get('bytes') or audio_bytes.get('audio_data')
            else:
                audio_data_bytes = audio_bytes
            
            if audio_data_bytes:
                st.audio(audio_data_bytes, format="audio/wav")
                audio_data, sr = librosa.load(io.BytesIO(audio_data_bytes), sr=None)
            
    except ImportError:
        st.warning("⚠️ Audio recording not available. Please use file upload instead.")

# Process audio if available
if audio_data is not None and sr is not None:
    duration_seconds = len(audio_data) / sr
    
    # Plot waveform
    st.write("### Audio Waveform & Prediction Window")
    
    max_start_time = max(0, duration_seconds - 2.0)
    
    # Sliders for time window selection
    col1, col2 = st.columns(2)
    with col1:
        start_time = st.slider("Start Time (s)", min_value=0.0, max_value=max_start_time, value=0.0, step=0.1)
    with col2:
        end_time = min(start_time + 2.0, duration_seconds)
        st.metric("End Time (s)", f"{end_time:.2f}")
    
    fig, ax = plt.subplots(figsize=(12, 4))
    
    # Time axis
    time = np.arange(len(audio_data)) / sr
    
    # Plot full waveform
    ax.plot(time, audio_data, color='#1f77b4', linewidth=0.5, alpha=0.7, label='Full Audio')
    
    # Highlight the selected window used for prediction
    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)
    window_time = time[start_sample:end_sample]
    window_audio = audio_data[start_sample:end_sample]
    
    ax.fill_between(window_time, window_audio, alpha=1.0, color='#ff7f0e', label=f'Prediction Window ({end_time - start_time:.1f}s)')
    
    # Add vertical lines at boundaries
    ax.axvline(start_time, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax.axvline(end_time, color='red', linestyle='--', linewidth=2, alpha=0.7)
    
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Amplitude')
    ax.set_title('Audio Waveform')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()
    
    # Extract features from selected window
    selected_audio = audio_data[start_sample:end_sample]
    mfcc = extract_mfcc(selected_audio, sr)
    
    st.success("✓ Audio processed successfully")
    
    # Make prediction
    mfcc_batch = np.expand_dims(mfcc, axis=0)
    prediction = float(model.predict(mfcc_batch, verbose=0)[0][0])
    
    # Display result
    st.markdown("---")
    
    if prediction > 0.5:
        gender = "🔵 Male"
        confidence = prediction
    else:
        gender = "🔴 Female"
        confidence = 1 - prediction
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Predicted Gender", gender)
    with col2:
        st.metric("Confidence", f"{confidence*100:.1f}%")
    
    # Prediction bar
    st.write("Prediction Score:")
    st.progress(prediction, text=f"{prediction:.4f}")
    
    st.markdown("---")
    st.caption("Score closer to 1.0 = Male | Score closer to 0.0 = Female")
    
    # Full file analysis
    st.markdown("---")
    st.write("### Full File Analysis")
    
    if st.button("🔍 Analyse Entire File", key="analyse_button"):
        st.info("Running predictions across entire file...")
        
        window_duration = 2.0
        step_size = 0.1
        max_start = duration_seconds - window_duration
        
        results = []
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        start_times = np.arange(0, max_start + step_size, step_size)
        
        for idx, start in enumerate(start_times):
            # Update progress
            progress = (idx + 1) / len(start_times)
            progress_bar.progress(progress)
            status_text.text(f"Processing: {progress*100:.0f}%")
            
            end = min(start + window_duration, duration_seconds)
            
            # Extract window
            start_sample = int(start * sr)
            end_sample = int(end * sr)
            window_audio = audio_data[start_sample:end_sample]
            
            # Extract features
            window_mfcc = extract_mfcc(window_audio, sr)
            
            # Make prediction
            pred = float(model.predict(np.expand_dims(window_mfcc, axis=0), verbose=0)[0][0])
            
            if pred > 0.5:
                gender = "Male"
                confidence = pred
            else:
                gender = "Female"
                confidence = 1 - pred
            
            results.append({
                'Start (s)': f"{start:.2f}",
                'End (s)': f"{end:.2f}",
                'Gender': gender,
                'Confidence': f"{confidence*100:.1f}%",
                'Score': f"{pred:.4f}"
            })
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        # Display results
        st.success(f"✓ Analysis complete!")
        
        import pandas as pd
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)
        
        # Summary stats
        male_count = sum(1 for r in results if r['Gender'] == 'Male')
        female_count = len(results) - male_count
        
        # Most common prediction
        most_common = 'Male' if male_count >= female_count else 'Female'
        
        # Average score
        scores = [float(r['Score']) for r in results]
        avg_score = np.mean(scores)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Predictions", len(results))
        with col2:
            st.metric("Male Predictions", male_count)
        with col3:
            st.metric("Female Predictions", female_count)
        
        col4, col5 = st.columns(2)
        with col4:
            st.metric("Most Common", most_common)
        with col5:
            st.metric("Average Score", f"{avg_score:.4f}")