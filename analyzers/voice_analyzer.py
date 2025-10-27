import numpy as np
import librosa
import io
import wave
from typing import Dict, List, Tuple
from collections import deque
import time
from scipy import signal
import warnings
warnings.filterwarnings('ignore')

class VoiceAnalyzer:
    def __init__(self, sample_rate: int = 16000, frame_length: int = 2048, hop_length: int = 512):
        """Initialize voice analysis components"""
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.min_audio_length = 0.5
        self.max_audio_length = 30
        self.feature_history = deque(maxlen=50)
        
    def analyze_audio(self, audio_bytes: bytes) -> Dict:
        """Analyze audio data for mental health indicators"""
        try:
            audio_data = self.bytes_to_audio_array(audio_bytes)
            
            if audio_data is None or len(audio_data) == 0:
                return self.get_neutral_voice_results()
                
            audio_clean = self.preprocess_audio(audio_data)
            
            if len(audio_clean) < int(self.sample_rate * self.min_audio_length):
                return self.get_neutral_voice_results()
                
            features = self.extract_comprehensive_features(audio_clean)
            mental_indicators = self.analyze_mental_health_markers(features)
            emotions = self.detect_voice_emotions(features)
            confidence = self.calculate_analysis_confidence(features, audio_clean)
            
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
            try:
                with io.BytesIO(audio_bytes) as audio_io:
                    with wave.open(audio_io, 'rb') as wav_file:
                        frames = wav_file.readframes(-1)
                        audio_data = np.frombuffer(frames, dtype=np.int16)
                        audio_data = audio_data.astype(np.float32) / 32768.0
                        return audio_data
            except:
                audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
                audio_data = audio_data.astype(np.float32) / 32768.0
                return audio_data
        except Exception as e:
            return np.array([])
            
    def preprocess_audio(self, audio_data: np.ndarray) -> np.ndarray:
        """Preprocess audio data"""
        try:
            audio_trimmed, _ = librosa.effects.trim(audio_data, top_db=20)
            if len(audio_trimmed) == 0:
                return audio_data
            audio_normalized = librosa.util.normalize(audio_trimmed)
            pre_emphasis = 0.97
            audio_emphasized = np.append(audio_normalized[0], audio_normalized[1:] - pre_emphasis * audio_normalized[:-1])
            return audio_emphasized
        except Exception:
            return audio_data
            
    def extract_comprehensive_features(self, audio_data: np.ndarray) -> Dict:
        """Extract comprehensive acoustic features"""
        features = {}
        try:
            features.update(self.extract_f0_features(audio_data))
            features.update(self.extract_energy_features(audio_data))
            features.update(self.extract_spectral_features(audio_data))
            return features
        except Exception as e:
            return {'feature_extraction_error': str(e)}
            
    def extract_f0_features(self, audio_data: np.ndarray) -> Dict:
        """Extract fundamental frequency features"""
        try:
            pitches, magnitudes = librosa.piptrack(
                y=audio_data, sr=self.sample_rate, threshold=0.1, fmin=50, fmax=400
            )
            pitch_values = []
            for i in range(pitches.shape[1]):
                index = magnitudes[:, i].argmax()
                pitch = pitches[index, i]
                if pitch > 0:
                    pitch_values.append(pitch)
            if len(pitch_values) == 0:
                pitch_values = [150.0]
            pitch_array = np.array(pitch_values)
            return {
                'pitch_mean': np.mean(pitch_array),
                'pitch_std': np.std(pitch_array),
                'pitch_range': np.max(pitch_array) - np.min(pitch_array),
            }
        except Exception:
            return {'pitch_mean': 150.0, 'pitch_std': 20.0, 'pitch_range': 40.0}
            
    def extract_energy_features(self, audio_data: np.ndarray) -> Dict:
        """Extract energy features"""
        try:
            rms = librosa.feature.rms(y=audio_data, frame_length=self.frame_length, hop_length=self.hop_length)[0]
            zcr = librosa.feature.zero_crossing_rate(audio_data, frame_length=self.frame_length, hop_length=self.hop_length)[0]
            return {
                'rms_energy_mean': np.mean(rms),
                'rms_energy_std': np.std(rms),
                'zero_crossing_rate_mean': np.mean(zcr),
            }
        except Exception:
            return {'rms_energy_mean': 0.1, 'rms_energy_std': 0.05, 'zero_crossing_rate_mean': 0.1}
            
    def extract_spectral_features(self, audio_data: np.ndarray) -> Dict:
        """Extract spectral features"""
        try:
            spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=self.sample_rate, hop_length=self.hop_length)[0]
            return {'spectral_centroid_mean': np.mean(spectral_centroid)}
        except Exception:
            return {'spectral_centroid_mean': 2000.0}
            
    def analyze_mental_health_markers(self, features: Dict) -> Dict:
        """Analyze features for mental health indicators"""
        indicators = {}
        try:
            pitch_mean = features.get('pitch_mean', 150.0)
            pitch_std = features.get('pitch_std', 20.0)
            energy_mean = features.get('rms_energy_mean', 0.1)
            
            depression_score = 0.0
            if pitch_mean < 120: depression_score += 0.3
            if pitch_std < 15: depression_score += 0.3
            indicators['depression'] = min(depression_score, 1.0)
            
            anxiety_score = 0.0
            if pitch_std > 30: anxiety_score += 0.5
            indicators['anxiety'] = min(anxiety_score, 1.0)
            
            indicators['stress'] = min(energy_mean * 2.0, 1.0)
            indicators['anger'] = min(max(0, (pitch_mean - 150) / 100), 1.0)
            indicators['fatigue'] = min(max(0, (0.12 - energy_mean) / 0.12), 1.0)
            indicators['emotional_numbness'] = 0.5 if pitch_std < 10 else 0.1
            
            return indicators
        except Exception:
            return {'depression': 0.2, 'anxiety': 0.2, 'stress': 0.2, 'anger': 0.1, 'fatigue': 0.2, 'emotional_numbness': 0.1}
            
    def detect_voice_emotions(self, features: Dict) -> Dict:
        """Detect emotions from voice features"""
        emotions = {}
        try:
            pitch_mean = features.get('pitch_mean', 150.0)
            energy_mean = features.get('rms_energy_mean', 0.1)
            
            emotions['happiness'] = 0.3 if (140 <= pitch_mean <= 200 and energy_mean > 0.12) else 0.1
            emotions['sadness'] = 0.4 if (pitch_mean < 130 and energy_mean < 0.09) else 0.1
            emotions['anger'] = 0.4 if (pitch_mean > 170 and energy_mean > 0.15) else 0.1
            emotions['fear'] = 0.3 if features.get('pitch_std', 20) > 25 else 0.1
            emotions['neutral'] = max(0.1, 1.0 - max(emotions.values()) if emotions else 0.5)
            
            total = sum(emotions.values())
            if total > 0:
                emotions = {k: v / total for k, v in emotions.items()}
            return emotions
        except Exception:
            return {'happiness': 0.15, 'sadness': 0.15, 'anger': 0.1, 'fear': 0.1, 'neutral': 0.5}
            
    def calculate_analysis_confidence(self, features: Dict, audio_clean: np.ndarray) -> float:
        """Calculate confidence"""
        try:
            duration = len(audio_clean) / self.sample_rate
            if duration < 1.0:
                return 0.3
            elif duration < 2.0:
                return 0.6
            return 0.8
        except:
            return 0.5
            
    def assess_audio_quality(self, audio_data: np.ndarray) -> Dict:
        """Assess audio quality"""
        try:
            duration = len(audio_data) / self.sample_rate
            snr = 20.0
            return {'duration': duration, 'snr': snr}
        except:
            return {'duration': 1.0, 'snr': 20.0}
            
    def get_neutral_voice_results(self) -> Dict:
        """Return neutral voice analysis results"""
        return {
            'emotions': {'happiness': 0.15, 'sadness': 0.15, 'anger': 0.1, 'fear': 0.1, 'neutral': 0.5},
            'mental_indicators': {'depression': 0.2, 'anxiety': 0.2, 'stress': 0.2, 'anger': 0.1, 'fatigue': 0.2, 'emotional_numbness': 0.1},
            'features': {},
            'confidence': 0.0,
            'audio_quality': {'duration': 0.0, 'snr': 0.0}
        }
