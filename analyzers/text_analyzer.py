import re
import numpy as np
from typing import Dict, List, Tuple
from collections import Counter, deque
import time

class TextAnalyzer:
    def __init__(self):
        """Initialize text analysis components"""
        self.analysis_history = deque(maxlen=100)
        self.models_loaded = False
        self.mental_health_patterns = self.initialize_patterns()
        self.emotion_lexicon = self.initialize_emotion_lexicon()
        
    def initialize_patterns(self) -> Dict:
        """Initialize mental health detection patterns"""
        return {
            'depression': [
                r'\b(depressed|sad|hopeless|worthless|empty|numb|lonely|isolated)\b',
                r'\b(can\'t sleep|insomnia|tired|exhausted|fatigue)\b',
                r'\b(no energy|no motivation|don\'t care|giving up)\b',
            ],
            'anxiety': [
                r'\b(anxious|worried|nervous|panic|scared|afraid|fearful)\b',
                r'\b(can\'t breathe|heart racing|sweating|trembling)\b',
                r'\b(overwhelming|stressed|tense|restless|on edge)\b',
            ],
            'suicidal_ideation': [
                r'\b(kill myself|end it all|want to die|suicide|suicidal)\b',
                r'\b(better off dead|wish I was dead|don\'t want to live)\b',
            ],
            'self_harm': [
                r'\b(cut myself|hurt myself|self harm|self-harm|cutting)\b',
                r'\b(burn myself|scratch myself|hit myself)\b',
            ],
            'panic_attack': [
                r'\b(panic attack|can\'t breathe|heart pounding|chest tight)\b',
                r'\b(dizzy|lightheaded|fear of dying|losing control)\b',
            ],
            'anger': [
                r'\b(angry|furious|rage|mad|pissed|irritated|frustrated)\b',
                r'\b(want to hit|want to scream|losing it|fed up)\b',
            ],
            'hopelessness': [
                r'\b(no hope|hopeless|pointless|no future|no way out)\b',
                r'\b(nothing will change|always be this way|giving up)\b',
            ],
            'dissociation': [
                r'\b(not real|disconnected|floating|watching myself|outside my body)\b',
                r'\b(foggy|hazy|dreamlike|unreal|detached|spaced out)\b',
            ],
            'emotional_numbness': [
                r'\b(feel nothing|emotionally numb|empty inside|void)\b',
                r'\b(can\'t feel|no emotions|emotionally dead|hollow)\b',
            ],
            'extreme_stress': [
                r'\b(can\'t cope|overwhelmed|breaking point|too much)\b',
                r'\b(falling apart|can\'t handle|stressed out|burned out)\b',
            ]
        }
        
    def initialize_emotion_lexicon(self) -> Dict:
        """Initialize emotion word lexicon - 10 emotions"""
        return {
            'happy': ['happy', 'joyful', 'excited', 'elated', 'cheerful', 'glad', 'pleased', 'delighted', 'content'],
            'sad': ['sad', 'unhappy', 'depressed', 'melancholy', 'sorrowful', 'gloomy', 'miserable', 'dejected', 'down'],
            'angry': ['angry', 'mad', 'furious', 'irritated', 'annoyed', 'rage', 'outraged', 'frustrated', 'resentful'],
            'fearful': ['afraid', 'scared', 'fearful', 'terrified', 'anxious', 'nervous', 'worried', 'frightened', 'panicked'],
            'surprised': ['surprised', 'amazed', 'astonished', 'shocked', 'startled', 'stunned', 'astounded', 'dumbfounded'],
            'disgusted': ['disgusted', 'repulsed', 'revolted', 'nauseated', 'sick', 'appalled', 'grossed out'],
            'trusting': ['trust', 'trusting', 'confident', 'secure', 'safe', 'comfortable', 'reassured', 'faith'],
            'anticipation': ['anticipating', 'expecting', 'looking forward', 'eager', 'hopeful', 'optimistic', 'excited'],
            'calm': ['calm', 'relaxed', 'peaceful', 'serene', 'tranquil', 'composed', 'zen', 'balanced', 'centered'],
            'confused': ['confused', 'puzzled', 'uncertain', 'unsure', 'bewildered', 'perplexed', 'lost', 'disoriented']
        }
        
    def analyze_text(self, text: str) -> Dict:
        """Analyze text for mental health indicators and emotions"""
        try:
            if not text or len(text.strip()) < 3:
                return self.get_neutral_text_results()
                
            processed_text = self.preprocess_text(text)
            text_features = self.extract_text_features(processed_text)
            emotions = self.analyze_emotions(text, processed_text)
            mental_indicators = self.detect_mental_health_indicators(processed_text)
            sentiment = self.analyze_sentiment(text)
            risk_scores = self.calculate_risk_scores(mental_indicators, emotions, sentiment)
            
            self.analysis_history.append({
                'timestamp': time.time(),
                'text': text[:100] + '...' if len(text) > 100 else text,
                'features': text_features,
                'emotions': emotions,
                'mental_indicators': mental_indicators,
                'sentiment': sentiment,
                'risk_scores': risk_scores
            })
            
            return {
                'emotions': emotions,
                'mental_indicators': mental_indicators,
                'sentiment': sentiment,
                'risk_scores': risk_scores,
                'text_features': text_features,
                'confidence': self.calculate_confidence(text, text_features)
            }
            
        except Exception as e:
            return {'error': str(e), **self.get_neutral_text_results()}
            
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for analysis"""
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        contractions = {
            "can't": "cannot", "won't": "will not", "n't": " not",
            "'re": " are", "'ve": " have", "'ll": " will",
            "'d": " would", "'m": " am"
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        return text
        
    def extract_text_features(self, text: str) -> Dict:
        """Extract linguistic features from text"""
        features = {}
        try:
            words = text.split()
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            features['word_count'] = len(words)
            features['sentence_count'] = len(sentences)
            features['avg_word_length'] = np.mean([len(word) for word in words]) if words else 0
            
            first_person_pronouns = ['i', 'me', 'my', 'myself', 'mine']
            first_person_count = sum(words.count(pronoun) for pronoun in first_person_pronouns)
            features['first_person_ratio'] = first_person_count / len(words) if words else 0
            
            negative_words = ['no', 'not', 'never', 'none', 'nothing']
            negative_count = sum(words.count(word) for word in negative_words)
            features['negative_word_ratio'] = negative_count / len(words) if words else 0
            
            return features
        except Exception:
            return {'word_count': 0, 'sentence_count': 0, 'avg_word_length': 0,
                    'first_person_ratio': 0, 'negative_word_ratio': 0}
            
    def analyze_emotions(self, original_text: str, processed_text: str) -> Dict:
        """Analyze emotions in text - 10 emotions"""
        emotions = self.lexicon_based_emotion_analysis(processed_text)
        
        all_emotions = ['happy', 'sad', 'angry', 'fearful', 'surprised', 'disgusted', 'trusting', 'anticipation', 'calm', 'confused']
        for emotion in all_emotions:
            if emotion not in emotions:
                emotions[emotion] = 0.05
                
        total = sum(emotions.values())
        if total > 0:
            emotions = {k: v / total for k, v in emotions.items()}
        return emotions
        
    def lexicon_based_emotion_analysis(self, text: str) -> Dict:
        """Analyze emotions using word lexicon"""
        words = text.split()
        emotion_scores = {}
        for emotion, word_list in self.emotion_lexicon.items():
            score = sum(1 for word in words if word in word_list)
            emotion_scores[emotion] = score / len(words) if words else 0
        return emotion_scores
        
    def detect_mental_health_indicators(self, text: str) -> Dict:
        """Detect mental health indicators using pattern matching"""
        indicators = {}
        
        for condition, patterns in self.mental_health_patterns.items():
            score = 0
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                score += len(matches)
            indicators[condition] = min(score / 5.0, 1.0)
            
        words = text.split()
        word_count = len(words)
        
        if word_count > 0:
            crisis_words = ['crisis', 'emergency', 'help me', 'save me', 'desperate']
            crisis_score = sum(1 for word in crisis_words if word in text)
            if crisis_score > 0:
                indicators['suicidal_ideation'] = min(indicators.get('suicidal_ideation', 0) + 0.3, 1.0)
                
        return indicators
        
    def analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment"""
        return self.simple_sentiment_analysis(text)
        
    def simple_sentiment_analysis(self, text: str) -> Dict:
        """Simple lexicon-based sentiment analysis"""
        positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'love', 'like', 'happy']
        negative_words = ['bad', 'terrible', 'awful', 'horrible', 'hate', 'sad', 'angry', 'worried']
        
        words = text.lower().split()
        positive_score = sum(1 for word in words if word in positive_words)
        negative_score = sum(1 for word in words if word in negative_words)
        total_score = positive_score + negative_score
        
        if total_score == 0:
            return {'positive': 0.3, 'negative': 0.3, 'neutral': 0.4}
        else:
            return {
                'positive': positive_score / total_score,
                'negative': negative_score / total_score,
                'neutral': max(0.1, 1.0 - (positive_score + negative_score) / len(words))
            }
            
    def calculate_risk_scores(self, mental_indicators: Dict, emotions: Dict, sentiment: Dict) -> Dict:
        """Calculate comprehensive risk scores"""
        risk_scores = {}
        try:
            high_risk_conditions = ['suicidal_ideation', 'self_harm', 'panic_attack']
            high_risk_score = max([mental_indicators.get(condition, 0) for condition in high_risk_conditions])
            
            medium_risk_conditions = ['depression', 'extreme_stress', 'hopelessness', 'dissociation']
            medium_risk_score = max([mental_indicators.get(condition, 0) for condition in medium_risk_conditions])
            
            distress_emotions = ['sadness', 'anger', 'fear']
            emotional_distress = sum([emotions.get(emotion, 0) for emotion in distress_emotions])
            
            overall_risk = high_risk_score * 0.5 + medium_risk_score * 0.3 + emotional_distress * 0.2
            
            negative_sentiment = sentiment.get('negative', 0)
            if negative_sentiment > 0.7:
                overall_risk = min(overall_risk + 0.1, 1.0)
                
            risk_scores = {
                'high_risk': high_risk_score,
                'medium_risk': medium_risk_score,
                'emotional_distress': emotional_distress,
                'overall_risk': overall_risk,
                'immediate_intervention': high_risk_score > 0.6,
                'professional_help_recommended': overall_risk > 0.5
            }
            return risk_scores
        except Exception:
            return {'high_risk': 0.1, 'medium_risk': 0.2, 'emotional_distress': 0.2,
                    'overall_risk': 0.2, 'immediate_intervention': False, 'professional_help_recommended': False}
            
    def calculate_confidence(self, text: str, features: Dict) -> float:
        """Calculate confidence in text analysis"""
        try:
            confidence = 1.0
            word_count = features.get('word_count', 0)
            if word_count < 5: confidence *= 0.3
            elif word_count < 10: confidence *= 0.6
            elif word_count < 20: confidence *= 0.8
            if not self.models_loaded: confidence *= 0.7
            if word_count > 50: confidence = min(confidence * 1.2, 1.0)
            return min(max(confidence, 0.1), 1.0)
        except Exception:
            return 0.5
            
    def get_neutral_text_results(self) -> Dict:
        """Return neutral text analysis results"""
        return {
            'emotions': {
                'happy': 0.1, 'sad': 0.1, 'angry': 0.05, 'fearful': 0.05,
                'surprised': 0.05, 'disgusted': 0.05, 'trusting': 0.1,
                'anticipation': 0.05, 'calm': 0.35, 'confused': 0.05
            },
            'mental_indicators': {'depression': 0.1, 'anxiety': 0.1, 'suicidal_ideation': 0.0, 'self_harm': 0.0, 'panic_attack': 0.0,
                                 'anger': 0.05, 'hopelessness': 0.05, 'dissociation': 0.0, 'emotional_numbness': 0.05, 'extreme_stress': 0.1},
            'sentiment': {'positive': 0.3, 'negative': 0.3, 'neutral': 0.4},
            'risk_scores': {'high_risk': 0.0, 'medium_risk': 0.1, 'emotional_distress': 0.2, 'overall_risk': 0.1,
                           'immediate_intervention': False, 'professional_help_recommended': False},
            'text_features': {},
            'confidence': 0.0
        }
