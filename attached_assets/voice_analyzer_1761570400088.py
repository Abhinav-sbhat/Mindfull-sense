import numpy as np
import librosa
import io
import wave
from typing import Dict, List, Tuple
from collections import deque
import time
from scipy import signal
from scipy.stats import kurtosis, skew
import warnings
warnings.filterwarnings('ignore')

# Optional sounddevice import (may not work in cloud environments)
try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except (ImportError, OSError):
    SOUNDDEVICE_AVAILABLE = False
    sd = None

class VoiceAnalyzer:
    def __init__(self, sample_rate: int = 16000, frame_length: int = 2048, hop_length: int = 512):
        """Initialize voice analysis components"""
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length
        
        # Audio processing parameters
        self.min_audio_length = 0.5  # Minimum seconds of audio needed
        self.max_audio_length = 30   # Maximum seconds to process
        
        # Feature history for temporal analysis
        self.feature_history = deque(maxlen=50)
        
        # Mental health relevant acoustic features
        self.mental_health_features = [
            'pitch_mean', 'pitch_std', 'pitch_range',
            'energy_mean', 'energy_std', 'energy_range',
            'spectral_centroid', 'spectral_bandwidth', 'spectral_rolloff',
            'mfcc_features', 'formant_features', 'voice_quality',
            'speech_rate', 'pause_patterns', 'vocal_tension'
        ]
        
    def analyze_audio(self, audio_bytes: bytes) -> Dict:
        """Analyze audio data for mental health indicators"""
        try:
            # Convert audio bytes to numpy array
            audio_data = self.bytes_to_audio_array(audio_bytes)
            
            if audio_data is None or len(audio_data) == 0:
                return self.get_neutral_voice_results()
                
            # Preprocess audio
            audio_clean = self.preprocess_audio(audio_data)
            
            if len(audio_clean) < int(self.sample_rate * self.min_audio_length):
                return self.get_neutral_voice_results()
                
            # Extract features
            features = self.extract_comprehensive_features(audio_clean)
            
            # Analyze mental health indicators
            mental_indicators = self.analyze_mental_health_markers(features)
            
            # Detect emotional states
            emotions = self.detect_voice_emotions(features)
            
            # Calculate confidence
            confidence = self.calculate_analysis_confidence(features, audio_clean)
            
            # Store in history
            self.feature_history.append({
                'timestamp': time.time(),
                'features': features,
                'mental_indicators': mental_indicators,
                'emotions': emotions
            })
            
            return {
                'emotions': emotions,
                'mental_indicators': mental_indicators,
                'features': features,
                'confidence': confidence,
                'audio_quality': self.assess_audio_quality(audio_clean)
            }
            
        except Exception as e:
            return {
                'error': str(e),
                **self.get_neutral_voice_results()
            }
            
    def bytes_to_audio_array(self, audio_bytes: bytes) -> np.ndarray:
        """Convert audio bytes to numpy array"""
        try:
            # Try to read as WAV file first
            try:
                with io.BytesIO(audio_bytes) as audio_io:
                    with wave.open(audio_io, 'rb') as wav_file:
                        frames = wav_file.readframes(-1)
                        audio_data = np.frombuffer(frames, dtype=np.int16)
                        # Convert to float and normalize
                        audio_data = audio_data.astype(np.float32) / 32768.0
                        return audio_data
            except:
                # If WAV reading fails, try direct conversion
                audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
                audio_data = audio_data.astype(np.float32) / 32768.0
                return audio_data
                
        except Exception as e:
            print(f"Error converting audio bytes: {e}")
            return np.array([])
            
    def preprocess_audio(self, audio_data: np.ndarray) -> np.ndarray:
        """Preprocess audio data for analysis"""
        try:
            # Remove silence
            audio_trimmed, _ = librosa.effects.trim(audio_data, top_db=20)
            
            if len(audio_trimmed) == 0:
                return audio_data
                
            # Normalize
            audio_normalized = librosa.util.normalize(audio_trimmed)
            
            # Apply pre-emphasis filter
            pre_emphasis = 0.97
            audio_emphasized = np.append(audio_normalized[0], audio_normalized[1:] - pre_emphasis * audio_normalized[:-1])
            
            return audio_emphasized
            
        except Exception:
            return audio_data
            
    def extract_comprehensive_features(self, audio_data: np.ndarray) -> Dict:
        """Extract comprehensive acoustic features"""
        features = {}
        
        try:
            # Fundamental frequency (F0) features
            f0_features = self.extract_f0_features(audio_data)
            features.update(f0_features)
            
            # Energy features
            energy_features = self.extract_energy_features(audio_data)
            features.update(energy_features)
            
            # Spectral features
            spectral_features = self.extract_spectral_features(audio_data)
            features.update(spectral_features)
            
            # MFCC features
            mfcc_features = self.extract_mfcc_features(audio_data)
            features.update(mfcc_features)
            
            # Voice quality features
            quality_features = self.extract_voice_quality_features(audio_data)
            features.update(quality_features)
            
            # Temporal features
            temporal_features = self.extract_temporal_features(audio_data)
            features.update(temporal_features)
            
            return features
            
        except Exception as e:
            return {'feature_extraction_error': str(e)}
            
    def extract_f0_features(self, audio_data: np.ndarray) -> Dict:
        """Extract fundamental frequency features"""
        try:
            # Extract pitch using librosa
            pitches, magnitudes = librosa.piptrack(
                y=audio_data, sr=self.sample_rate,
                threshold=0.1, fmin=50, fmax=400
            )
            
            # Get pitch values
            pitch_values = []
            for i in range(pitches.shape[1]):
                index = magnitudes[:, i].argmax()
                pitch = pitches[index, i]
                if pitch > 0:
                    pitch_values.append(pitch)
                    
            if len(pitch_values) == 0:
                pitch_values = [150.0]  # Default pitch
                
            pitch_array = np.array(pitch_values)
            
            return {
                'pitch_mean': np.mean(pitch_array),
                'pitch_std': np.std(pitch_array),
                'pitch_min': np.min(pitch_array),
                'pitch_max': np.max(pitch_array),
                'pitch_range': np.max(pitch_array) - np.min(pitch_array),
                'pitch_median': np.median(pitch_array)
            }
            
        except Exception:
            return {
                'pitch_mean': 150.0, 'pitch_std': 20.0, 'pitch_min': 130.0,
                'pitch_max': 170.0, 'pitch_range': 40.0, 'pitch_median': 150.0
            }
            
    def extract_energy_features(self, audio_data: np.ndarray) -> Dict:
        """Extract energy-related features"""
        try:
            # RMS energy
            rms = librosa.feature.rms(y=audio_data, frame_length=self.frame_length, hop_length=self.hop_length)[0]
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio_data, frame_length=self.frame_length, hop_length=self.hop_length)[0]
            
            return {
                'rms_energy_mean': np.mean(rms),
                'rms_energy_std': np.std(rms),
                'rms_energy_max': np.max(rms),
                'zero_crossing_rate_mean': np.mean(zcr),
                'zero_crossing_rate_std': np.std(zcr),
                'energy_entropy': self.calculate_energy_entropy(rms)
            }
            
        except Exception:
            return {
                'rms_energy_mean': 0.1, 'rms_energy_std': 0.05, 'rms_energy_max': 0.2,
                'zero_crossing_rate_mean': 0.1, 'zero_crossing_rate_std': 0.05, 'energy_entropy': 2.0
            }
            
    def extract_spectral_features(self, audio_data: np.ndarray) -> Dict:
        """Extract spectral features"""
        try:
            # Spectral centroid
            spectral_centroid = librosa.feature.spectral_centroid(
                y=audio_data, sr=self.sample_rate, hop_length=self.hop_length
            )[0]
            
            # Spectral bandwidth
            spectral_bandwidth = librosa.feature.spectral_bandwidth(
                y=audio_data, sr=self.sample_rate, hop_length=self.hop_length
            )[0]
            
            # Spectral rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(
                y=audio_data, sr=self.sample_rate, hop_length=self.hop_length
            )[0]
            
            # Spectral contrast
            spectral_contrast = librosa.feature.spectral_contrast(
                y=audio_data, sr=self.sample_rate, hop_length=self.hop_length
            )
            
            return {
                'spectral_centroid_mean': np.mean(spectral_centroid),
                'spectral_centroid_std': np.std(spectral_centroid),
                'spectral_bandwidth_mean': np.mean(spectral_bandwidth),
                'spectral_bandwidth_std': np.std(spectral_bandwidth),
                'spectral_rolloff_mean': np.mean(spectral_rolloff),
                'spectral_rolloff_std': np.std(spectral_rolloff),
                'spectral_contrast_mean': np.mean(spectral_contrast),
                'spectral_contrast_std': np.std(spectral_contrast)
            }
            
        except Exception:
            return {
                'spectral_centroid_mean': 2000.0, 'spectral_centroid_std': 500.0,
                'spectral_bandwidth_mean': 1500.0, 'spectral_bandwidth_std': 300.0,
                'spectral_rolloff_mean': 4000.0, 'spectral_rolloff_std': 800.0,
                'spectral_contrast_mean': 15.0, 'spectral_contrast_std': 5.0
            }
            
    def extract_mfcc_features(self, audio_data: np.ndarray) -> Dict:
        """Extract MFCC features"""
        try:
            mfccs = librosa.feature.mfcc(
                y=audio_data, sr=self.sample_rate, n_mfcc=13,
                n_fft=self.frame_length, hop_length=self.hop_length
            )
            
            mfcc_features = {}
            for i in range(13):
                mfcc_features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i])
                mfcc_features[f'mfcc_{i+1}_std'] = np.std(mfccs[i])
                
            return mfcc_features
            
        except Exception:
            # Return default MFCC values
            mfcc_features = {}
            for i in range(13):
                mfcc_features[f'mfcc_{i+1}_mean'] = 0.0
                mfcc_features[f'mfcc_{i+1}_std'] = 1.0
            return mfcc_features
            
    def extract_voice_quality_features(self, audio_data: np.ndarray) -> Dict:
        """Extract voice quality features relevant to mental health"""
        try:
            # Jitter and Shimmer approximations
            jitter = self.calculate_jitter(audio_data)
            shimmer = self.calculate_shimmer(audio_data)
            
            # Harmonic-to-noise ratio approximation
            hnr = self.calculate_hnr(audio_data)
            
            # Vocal tract features
            formants = self.estimate_formants(audio_data)
            
            return {
                'jitter': jitter,
                'shimmer': shimmer,
                'hnr': hnr,
                'formant_f1': formants.get('f1', 500.0),
                'formant_f2': formants.get('f2', 1500.0),
                'formant_f3': formants.get('f3', 2500.0),
                'vocal_tension': self.estimate_vocal_tension(audio_data)
            }
            
        except Exception:
            return {
                'jitter': 0.005, 'shimmer': 0.05, 'hnr': 15.0,
                'formant_f1': 500.0, 'formant_f2': 1500.0, 'formant_f3': 2500.0,
                'vocal_tension': 0.3
            }
            
    def extract_temporal_features(self, audio_data: np.ndarray) -> Dict:
        """Extract temporal speech features"""
        try:
            # Speech rate estimation
            speech_rate = self.estimate_speech_rate(audio_data)
            
            # Pause patterns
            pause_features = self.analyze_pause_patterns(audio_data)
            
            # Rhythm features
            rhythm_features = self.analyze_rhythm_patterns(audio_data)
            
            return {
                'speech_rate': speech_rate,
                **pause_features,
                **rhythm_features
            }
            
        except Exception:
            return {
                'speech_rate': 4.0, 'pause_ratio': 0.2, 'avg_pause_duration': 0.5,
                'rhythm_regularity': 0.6, 'rhythm_variability': 0.4
            }
            
    def analyze_mental_health_markers(self, features: Dict) -> Dict:
        """Analyze features for mental health indicators"""
        indicators = {}
        
        try:
            # Depression indicators
            # Low pitch, reduced pitch variation, slower speech
            pitch_mean = features.get('pitch_mean', 150.0)
            pitch_std = features.get('pitch_std', 20.0)
            speech_rate = features.get('speech_rate', 4.0)
            
            depression_score = 0.0
            if pitch_mean < 120:  # Low pitch
                depression_score += 0.3
            if pitch_std < 15:  # Low pitch variation
                depression_score += 0.3
            if speech_rate < 3:  # Slow speech
                depression_score += 0.4
                
            indicators['depression'] = min(depression_score, 1.0)
            
            # Anxiety indicators
            # High pitch variation, fast speech, high energy
            energy_mean = features.get('rms_energy_mean', 0.1)
            jitter = features.get('jitter', 0.005)
            
            anxiety_score = 0.0
            if pitch_std > 30:  # High pitch variation
                anxiety_score += 0.3
            if speech_rate > 6:  # Fast speech
                anxiety_score += 0.3
            if jitter > 0.01:  # Voice tremor
                anxiety_score += 0.4
                
            indicators['anxiety'] = min(anxiety_score, 1.0)
            
            # Stress indicators
            # Vocal tension, irregular rhythm
            vocal_tension = features.get('vocal_tension', 0.3)
            rhythm_variability = features.get('rhythm_variability', 0.4)
            
            stress_score = vocal_tension * 0.6 + min(rhythm_variability, 1.0) * 0.4
            indicators['stress'] = min(stress_score, 1.0)
            
            # Anger indicators
            # High pitch, high energy, fast speech
            anger_score = 0.0
            if pitch_mean > 180:  # High pitch
                anger_score += 0.3
            if energy_mean > 0.15:  # High energy
                anger_score += 0.3
            if speech_rate > 5:  # Fast speech
                anger_score += 0.4
                
            indicators['anger'] = min(anger_score, 1.0)
            
            # Fatigue indicators
            # Low energy, long pauses, slow speech
            pause_ratio = features.get('pause_ratio', 0.2)
            
            fatigue_score = 0.0
            if energy_mean < 0.08:  # Low energy
                fatigue_score += 0.4
            if pause_ratio > 0.3:  # Many pauses
                fatigue_score += 0.3
            if speech_rate < 3:  # Slow speech
                fatigue_score += 0.3
                
            indicators['fatigue'] = min(fatigue_score, 1.0)
            
            # Emotional numbness indicators
            # Monotone speech, low variation
            zcr_std = features.get('zero_crossing_rate_std', 0.05)
            
            numbness_score = 0.0
            if pitch_std < 10:  # Very monotone
                numbness_score += 0.5
            if zcr_std < 0.03:  # Low variation in voice quality
                numbness_score += 0.5
                
            indicators['emotional_numbness'] = min(numbness_score, 1.0)
            
            return indicators
            
        except Exception:
            return {
                'depression': 0.2, 'anxiety': 0.2, 'stress': 0.2,
                'anger': 0.1, 'fatigue': 0.2, 'emotional_numbness': 0.1
            }
            
    def detect_voice_emotions(self, features: Dict) -> Dict:
        """Detect emotions from voice features"""
        emotions = {}
        
        try:
            pitch_mean = features.get('pitch_mean', 150.0)
            pitch_std = features.get('pitch_std', 20.0)
            energy_mean = features.get('rms_energy_mean', 0.1)
            speech_rate = features.get('speech_rate', 4.0)
            
            # Happiness: moderate-high pitch, high energy, normal-fast rate
            happiness = 0.0
            if 140 <= pitch_mean <= 200:
                happiness += 0.3
            if energy_mean > 0.12:
                happiness += 0.3
            if speech_rate > 4:
                happiness += 0.4
            emotions['happiness'] = min(happiness, 1.0)
            
            # Sadness: low pitch, low energy, slow rate
            sadness = 0.0
            if pitch_mean < 130:
                sadness += 0.4
            if energy_mean < 0.09:
                sadness += 0.3
            if speech_rate < 3.5:
                sadness += 0.3
            emotions['sadness'] = min(sadness, 1.0)
            
            # Anger: high pitch, high energy, fast rate
            anger = 0.0
            if pitch_mean > 170:
                anger += 0.3
            if energy_mean > 0.15:
                anger += 0.4
            if speech_rate > 5:
                anger += 0.3
            emotions['anger'] = min(anger, 1.0)
            
            # Fear: high pitch variation, trembling voice
            fear = 0.0
            if pitch_std > 25:
                fear += 0.5
            if features.get('jitter', 0.005) > 0.008:
                fear += 0.5
            emotions['fear'] = min(fear, 1.0)
            
            # Neutral: moderate values
            neutral = max(0.1, 1.0 - max(emotions.values()) if emotions else 0.5)
            emotions['neutral'] = neutral
            
            # Normalize emotions
            total = sum(emotions.values())
            if total > 0:
                emotions = {k: v / total for k, v in emotions.items()}
                
            return emotions
            
        except Exception:
            return {
                'happiness': 0.15, 'sadness': 0.15, 'anger': 0.1,
                'fear': 0.1, 'neutral': 0.5
            }
            
    # Helper methods for feature calculation
    def calculate_jitter(self, audio_data: np.ndarray) -> float:
        """Approximate jitter calculation"""
        try:
            # Simple jitter approximation based on pitch period variations
            autocorr = np.correlate(audio_data, audio_data, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            
            # Find peaks (periods)
            peaks = signal.find_peaks(autocorr[1:], height=0.1*np.max(autocorr))[0]
            
            if len(peaks) < 2:
                return 0.005  # Default value
                
            periods = np.diff(peaks)
            if len(periods) < 2:
                return 0.005
                
            jitter = np.std(periods) / np.mean(periods)
            return min(max(jitter, 0.0), 0.1)
            
        except Exception:
            return 0.005
            
    def calculate_shimmer(self, audio_data: np.ndarray) -> float:
        """Approximate shimmer calculation"""
        try:
            # RMS energy in overlapping frames
            frame_size = int(0.025 * self.sample_rate)  # 25ms frames
            hop_size = int(0.01 * self.sample_rate)     # 10ms hop
            
            rms_values = []
            for i in range(0, len(audio_data) - frame_size, hop_size):
                frame = audio_data[i:i + frame_size]
                rms = np.sqrt(np.mean(frame**2))
                if rms > 0:
                    rms_values.append(rms)
                    
            if len(rms_values) < 2:
                return 0.05
                
            rms_array = np.array(rms_values)
            shimmer = np.std(rms_array) / np.mean(rms_array)
            return min(max(shimmer, 0.0), 0.5)
            
        except Exception:
            return 0.05
            
    def calculate_hnr(self, audio_data: np.ndarray) -> float:
        """Approximate Harmonic-to-Noise Ratio"""
        try:
            # Simple HNR approximation
            autocorr = np.correlate(audio_data, audio_data, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            
            # Find the maximum correlation (periodicity)
            max_corr = np.max(autocorr[1:int(len(autocorr)/4)])
            noise_level = np.mean(autocorr[int(len(autocorr)/2):])
            
            if noise_level > 0:
                hnr = 10 * np.log10(max_corr / noise_level)
                return min(max(hnr, 0.0), 30.0)
            else:
                return 15.0
                
        except Exception:
            return 15.0
            
    def estimate_formants(self, audio_data: np.ndarray) -> Dict:
        """Estimate formant frequencies"""
        try:
            # Simple formant estimation using LPC
            # This is a simplified version
            stft = librosa.stft(audio_data, n_fft=self.frame_length, hop_length=self.hop_length)
            magnitude = np.abs(stft)
            
            # Find spectral peaks as formant approximations
            freq_bins = librosa.fft_frequencies(sr=self.sample_rate, n_fft=self.frame_length)
            
            # Average spectrum
            avg_spectrum = np.mean(magnitude, axis=1)
            
            # Find peaks
            peaks = signal.find_peaks(avg_spectrum, height=0.1*np.max(avg_spectrum), distance=10)[0]
            
            formant_freqs = freq_bins[peaks][:3]  # First 3 formants
            
            formants = {}
            if len(formant_freqs) >= 1:
                formants['f1'] = formant_freqs[0]
            if len(formant_freqs) >= 2:
                formants['f2'] = formant_freqs[1]
            if len(formant_freqs) >= 3:
                formants['f3'] = formant_freqs[2]
                
            # Default values if not found
            formants.setdefault('f1', 500.0)
            formants.setdefault('f2', 1500.0)
            formants.setdefault('f3', 2500.0)
            
            return formants
            
        except Exception:
            return {'f1': 500.0, 'f2': 1500.0, 'f3': 2500.0}
            
    def estimate_vocal_tension(self, audio_data: np.ndarray) -> float:
        """Estimate vocal tension"""
        try:
            # Vocal tension can be estimated from spectral characteristics
            spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=self.sample_rate)[0]
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio_data, sr=self.sample_rate)[0]
            
            # Higher spectral centroid and bandwidth may indicate tension
            tension = (np.mean(spectral_centroid) / 4000.0 + np.mean(spectral_bandwidth) / 2000.0) / 2
            return min(max(tension, 0.0), 1.0)
            
        except Exception:
            return 0.3
            
    def estimate_speech_rate(self, audio_data: np.ndarray) -> float:
        """Estimate speech rate (syllables per second)"""
        try:
            # Simple speech rate estimation based on energy peaks
            rms = librosa.feature.rms(y=audio_data, frame_length=1024, hop_length=512)[0]
            
            # Find energy peaks (potential syllables)
            peaks = signal.find_peaks(rms, height=0.1*np.max(rms), distance=8)[0]
            
            duration = len(audio_data) / self.sample_rate
            speech_rate = len(peaks) / duration if duration > 0 else 4.0
            
            return min(max(speech_rate, 1.0), 10.0)
            
        except Exception:
            return 4.0
            
    def analyze_pause_patterns(self, audio_data: np.ndarray) -> Dict:
        """Analyze pause patterns in speech"""
        try:
            # Detect pauses based on low energy regions
            rms = librosa.feature.rms(y=audio_data, frame_length=2048, hop_length=1024)[0]
            threshold = 0.01 * np.max(rms)
            
            # Find pause regions
            pause_mask = rms < threshold
            pause_regions = []
            in_pause = False
            pause_start = 0
            
            for i, is_pause in enumerate(pause_mask):
                if is_pause and not in_pause:
                    pause_start = i
                    in_pause = True
                elif not is_pause and in_pause:
                    pause_regions.append(i - pause_start)
                    in_pause = False
                    
            if in_pause:
                pause_regions.append(len(pause_mask) - pause_start)
                
            if len(pause_regions) == 0:
                return {'pause_ratio': 0.1, 'avg_pause_duration': 0.1}
                
            # Convert to time
            hop_time = 1024 / self.sample_rate
            pause_durations = [p * hop_time for p in pause_regions]
            total_pause_time = sum(pause_durations)
            total_time = len(audio_data) / self.sample_rate
            
            return {
                'pause_ratio': total_pause_time / total_time if total_time > 0 else 0.1,
                'avg_pause_duration': np.mean(pause_durations) if pause_durations else 0.1
            }
            
        except Exception:
            return {'pause_ratio': 0.2, 'avg_pause_duration': 0.3}
            
    def analyze_rhythm_patterns(self, audio_data: np.ndarray) -> Dict:
        """Analyze rhythm and timing patterns"""
        try:
            # Analyze rhythm based on energy envelope
            rms = librosa.feature.rms(y=audio_data, frame_length=2048, hop_length=512)[0]
            
            # Calculate rhythm regularity
            autocorr = np.correlate(rms, rms, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            
            # Find rhythmic peaks
            peaks = signal.find_peaks(autocorr[1:], height=0.1*np.max(autocorr))[0]
            
            if len(peaks) < 2:
                return {'rhythm_regularity': 0.5, 'rhythm_variability': 0.5}
                
            # Calculate rhythm regularity and variability
            intervals = np.diff(peaks)
            regularity = 1.0 - (np.std(intervals) / (np.mean(intervals) + 1e-6))
            variability = np.std(intervals) / (np.mean(intervals) + 1e-6)
            
            return {
                'rhythm_regularity': min(max(regularity, 0.0), 1.0),
                'rhythm_variability': min(max(variability, 0.0), 2.0)
            }
            
        except Exception:
            return {'rhythm_regularity': 0.6, 'rhythm_variability': 0.4}
            
    def calculate_energy_entropy(self, rms: np.ndarray) -> float:
        """Calculate energy entropy"""
        try:
            # Normalize RMS values
            rms_norm = rms / (np.sum(rms) + 1e-8)
            
            # Calculate entropy
            entropy = -np.sum(rms_norm * np.log2(rms_norm + 1e-8))
            return min(max(entropy, 0.0), 10.0)
            
        except Exception:
            return 2.0
            
    def calculate_analysis_confidence(self, features: Dict, audio_data: np.ndarray) -> float:
        """Calculate confidence in the voice analysis"""
        try:
            confidence = 1.0
            
            # Reduce confidence for short audio
            duration = len(audio_data) / self.sample_rate
            if duration < 1.0:
                confidence *= 0.5
            elif duration < 2.0:
                confidence *= 0.8
                
            # Reduce confidence for low energy audio
            energy = features.get('rms_energy_mean', 0.1)
            if energy < 0.05:
                confidence *= 0.6
                
            # Check for feature extraction errors
            if 'feature_extraction_error' in features:
                confidence *= 0.3
                
            return min(max(confidence, 0.1), 1.0)
            
        except Exception:
            return 0.5
            
    def assess_audio_quality(self, audio_data: np.ndarray) -> Dict:
        """Assess audio quality metrics"""
        try:
            # Signal-to-noise ratio approximation
            signal_power = np.mean(audio_data**2)
            noise_power = np.var(audio_data - signal.medfilt(audio_data, kernel_size=3))
            snr = 10 * np.log10(signal_power / (noise_power + 1e-8))
            
            # Clipping detection
            clipping_ratio = np.sum(np.abs(audio_data) > 0.95) / len(audio_data)
            
            # Dynamic range
            dynamic_range = np.max(audio_data) - np.min(audio_data)
            
            return {
                'snr': min(max(snr, 0.0), 60.0),
                'clipping_ratio': clipping_ratio,
                'dynamic_range': dynamic_range,
                'duration': len(audio_data) / self.sample_rate
            }
            
        except Exception:
            return {
                'snr': 20.0, 'clipping_ratio': 0.0,
                'dynamic_range': 1.0, 'duration': 1.0
            }
            
    def get_neutral_voice_results(self) -> Dict:
        """Return neutral voice analysis results"""
        return {
            'emotions': {
                'happiness': 0.15, 'sadness': 0.15, 'anger': 0.1,
                'fear': 0.1, 'neutral': 0.5
            },
            'mental_indicators': {
                'depression': 0.2, 'anxiety': 0.2, 'stress': 0.2,
                'anger': 0.1, 'fatigue': 0.2, 'emotional_numbness': 0.1
            },
            'features': {},
            'confidence': 0.0,
            'audio_quality': {
                'snr': 0.0, 'clipping_ratio': 1.0,
                'dynamic_range': 0.0, 'duration': 0.0
            }
        }
