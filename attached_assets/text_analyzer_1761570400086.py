import re
import numpy as np
from typing import Dict, List, Tuple
from collections import Counter, deque
import time
import os

# Try to import transformers, fall back to simple analysis if not available
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

class TextAnalyzer:
    def __init__(self):
        """Initialize text analysis components"""
        self.analysis_history = deque(maxlen=100)
        
        # Initialize NLP models if available
        if TRANSFORMERS_AVAILABLE:
            try:
                # Load lightweight models for emotion and sentiment analysis
                self.emotion_analyzer = pipeline(
                    "text-classification",
                    model="j-hartmann/emotion-english-distilroberta-base",
                    return_all_scores=True
                )
                
                self.sentiment_analyzer = pipeline(
                    "sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english"
                )
                
                self.models_loaded = True
            except Exception as e:
                print(f"Warning: Could not load transformers models: {e}")
                self.models_loaded = False
        else:
            self.models_loaded = False
            
        # Mental health keywords and patterns
        self.mental_health_patterns = self.initialize_patterns()
        
        # Emotion lexicon
        self.emotion_lexicon = self.initialize_emotion_lexicon()
        
    def initialize_patterns(self) -> Dict:
        """Initialize mental health detection patterns"""
        return {
            'depression': [
                r'\b(depressed|sad|hopeless|worthless|empty|numb|lonely|isolated)\b',
                r'\b(can\'t sleep|insomnia|tired|exhausted|fatigue)\b',
                r'\b(no energy|no motivation|don\'t care|giving up)\b',
                r'\b(hate myself|useless|burden|failure)\b'
            ],
            'anxiety': [
                r'\b(anxious|worried|nervous|panic|scared|afraid|fearful)\b',
                r'\b(can\'t breathe|heart racing|sweating|trembling|shaking)\b',
                r'\b(overwhelming|stressed|tense|restless|on edge)\b',
                r'\b(worry about|afraid of|scared of|panic about)\b'
            ],
            'suicidal_ideation': [
                r'\b(kill myself|end it all|want to die|suicide|suicidal)\b',
                r'\b(better off dead|wish I was dead|don\'t want to live)\b',
                r'\b(end the pain|can\'t go on|no point in living)\b'
            ],
            'self_harm': [
                r'\b(cut myself|hurt myself|self harm|self-harm|cutting)\b',
                r'\b(burn myself|scratch myself|hit myself|punish myself)\b',
                r'\b(deserve pain|need to hurt|cutting helps)\b'
            ],
            'panic_attack': [
                r'\b(panic attack|can\'t breathe|heart pounding|chest tight)\b',
                r'\b(dizzy|lightheaded|nausea|sweating profusely)\b',
                r'\b(fear of dying|losing control|going crazy)\b'
            ],
            'anger': [
                r'\b(angry|furious|rage|mad|pissed|irritated|frustrated)\b',
                r'\b(want to hit|want to scream|losing it|fed up)\b',
                r'\b(hate everyone|can\'t stand|makes me sick)\b'
            ],
            'hopelessness': [
                r'\b(no hope|hopeless|pointless|no future|no way out)\b',
                r'\b(nothing will change|always be this way|no point)\b',
                r'\b(giving up|can\'t see|no light|trapped)\b'
            ],
            'dissociation': [
                r'\b(not real|disconnected|floating|watching myself|outside my body)\b',
                r'\b(foggy|hazy|dreamlike|unreal|detached|spaced out)\b',
                r'\b(feel nothing|numb|empty|void|blank)\b'
            ],
            'emotional_numbness': [
                r'\b(feel nothing|emotionally numb|empty inside|void)\b',
                r'\b(can\'t feel|no emotions|emotionally dead|hollow)\b',
                r'\b(like a robot|going through motions|fake emotions)\b'
            ],
            'extreme_stress': [
                r'\b(can\'t cope|overwhelmed|breaking point|too much)\b',
                r'\b(falling apart|can\'t handle|stressed out|burned out)\b',
                r'\b(pressure|crushing|suffocating|drowning)\b'
            ]
        }
        
    def initialize_emotion_lexicon(self) -> Dict:
        """Initialize emotion word lexicon"""
        return {
            'joy': ['happy', 'joyful', 'excited', 'elated', 'cheerful', 'glad', 'pleased', 'delighted'],
            'sadness': ['sad', 'unhappy', 'depressed', 'melancholy', 'sorrowful', 'gloomy', 'dejected'],
            'anger': ['angry', 'mad', 'furious', 'irritated', 'annoyed', 'rage', 'frustrated', 'livid'],
            'fear': ['afraid', 'scared', 'fearful', 'terrified', 'anxious', 'nervous', 'worried', 'panic'],
            'surprise': ['surprised', 'amazed', 'astonished', 'shocked', 'startled', 'stunned'],
            'disgust': ['disgusted', 'repulsed', 'revolted', 'nauseated', 'sick', 'appalled'],
            'love': ['love', 'adore', 'cherish', 'treasure', 'care', 'affection', 'devoted'],
            'hope': ['hopeful', 'optimistic', 'confident', 'positive', 'encouraged', 'inspired'],
            'guilt': ['guilty', 'ashamed', 'regret', 'sorry', 'remorseful', 'embarrassed'],
            'pride': ['proud', 'accomplished', 'satisfied', 'confident', 'successful']
        }
        
    def analyze_text(self, text: str) -> Dict:
        """Analyze text for mental health indicators and emotions"""
        try:
            if not text or len(text.strip()) < 3:
                return self.get_neutral_text_results()
                
            # Preprocess text
            processed_text = self.preprocess_text(text)
            
            # Extract basic features
            text_features = self.extract_text_features(processed_text)
            
            # Analyze emotions
            emotions = self.analyze_emotions(text, processed_text)
            
            # Detect mental health indicators
            mental_indicators = self.detect_mental_health_indicators(processed_text)
            
            # Analyze sentiment
            sentiment = self.analyze_sentiment(text)
            
            # Calculate risk scores
            risk_scores = self.calculate_risk_scores(mental_indicators, emotions, sentiment)
            
            # Store in history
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
            return {
                'error': str(e),
                **self.get_neutral_text_results()
            }
            
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for analysis"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Handle contractions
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
            # Basic statistics
            words = text.split()
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            features['word_count'] = len(words)
            features['sentence_count'] = len(sentences)
            features['avg_word_length'] = np.mean([len(word) for word in words]) if words else 0
            features['avg_sentence_length'] = len(words) / len(sentences) if sentences else 0
            
            # Punctuation analysis
            exclamation_count = text.count('!')
            question_count = text.count('?')
            features['exclamation_ratio'] = exclamation_count / len(text) if text else 0
            features['question_ratio'] = question_count / len(text) if text else 0
            
            # Personal pronouns (self-reference indicators)
            first_person_pronouns = ['i', 'me', 'my', 'myself', 'mine']
            first_person_count = sum(words.count(pronoun) for pronoun in first_person_pronouns)
            features['first_person_ratio'] = first_person_count / len(words) if words else 0
            
            # Negative words
            negative_words = ['no', 'not', 'never', 'none', 'nothing', 'nobody', 'nowhere', 'neither', 'nor']
            negative_count = sum(words.count(word) for word in negative_words)
            features['negative_word_ratio'] = negative_count / len(words) if words else 0
            
            # Emotional intensity words
            intensity_words = ['very', 'extremely', 'really', 'so', 'too', 'quite', 'rather', 'pretty', 'totally']
            intensity_count = sum(words.count(word) for word in intensity_words)
            features['intensity_word_ratio'] = intensity_count / len(words) if words else 0
            
            # Repetition analysis
            word_freq = Counter(words)
            repeated_words = [word for word, count in word_freq.items() if count > 1]
            features['repetition_ratio'] = len(repeated_words) / len(set(words)) if words else 0
            
            return features
            
        except Exception:
            return {
                'word_count': 0, 'sentence_count': 0, 'avg_word_length': 0,
                'avg_sentence_length': 0, 'exclamation_ratio': 0, 'question_ratio': 0,
                'first_person_ratio': 0, 'negative_word_ratio': 0,
                'intensity_word_ratio': 0, 'repetition_ratio': 0
            }
            
    def analyze_emotions(self, original_text: str, processed_text: str) -> Dict:
        """Analyze emotions in text using multiple approaches"""
        emotions = {}
        
        # Try transformer-based analysis first
        if self.models_loaded:
            try:
                emotion_results = self.emotion_analyzer(original_text)
                if emotion_results and len(emotion_results) > 0:
                    for emotion_data in emotion_results[0]:
                        emotions[emotion_data['label'].lower()] = emotion_data['score']
            except Exception as e:
                print(f"Transformer emotion analysis failed: {e}")
                
        # Fallback to lexicon-based analysis
        if not emotions:
            emotions = self.lexicon_based_emotion_analysis(processed_text)
            
        # Ensure we have all basic emotions
        basic_emotions = ['joy', 'sadness', 'anger', 'fear', 'surprise', 'disgust']
        for emotion in basic_emotions:
            if emotion not in emotions:
                emotions[emotion] = 0.1
                
        # Normalize emotions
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
                
            # Normalize score
            indicators[condition] = min(score / 5.0, 1.0)  # Scale to 0-1
            
        # Additional semantic analysis
        words = text.split()
        word_count = len(words)
        
        # Enhance scores based on context
        if word_count > 0:
            # Check for crisis keywords
            crisis_words = ['crisis', 'emergency', 'help me', 'save me', 'desperate']
            crisis_score = sum(1 for word in crisis_words if word in text)
            if crisis_score > 0:
                indicators['suicidal_ideation'] = min(indicators.get('suicidal_ideation', 0) + 0.3, 1.0)
                
            # Check for isolation words
            isolation_words = ['alone', 'lonely', 'isolated', 'nobody cares', 'no friends']
            isolation_score = sum(1 for word in isolation_words if word in text)
            if isolation_score > 0:
                indicators['depression'] = min(indicators.get('depression', 0) + 0.2, 1.0)
                
        return indicators
        
    def analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment using multiple approaches"""
        sentiment = {}
        
        # Try transformer-based sentiment analysis
        if self.models_loaded:
            try:
                result = self.sentiment_analyzer(text)
                if result and len(result) > 0:
                    label = result[0]['label'].lower()
                    score = result[0]['score']
                    
                    if label == 'positive':
                        sentiment = {'positive': score, 'negative': 1 - score, 'neutral': 0.1}
                    else:
                        sentiment = {'positive': 1 - score, 'negative': score, 'neutral': 0.1}
            except Exception:
                pass
                
        # Fallback to simple lexicon-based sentiment
        if not sentiment:
            sentiment = self.simple_sentiment_analysis(text)
            
        return sentiment
        
    def simple_sentiment_analysis(self, text: str) -> Dict:
        """Simple lexicon-based sentiment analysis"""
        positive_words = [
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic',
            'love', 'like', 'enjoy', 'happy', 'pleased', 'satisfied', 'glad',
            'better', 'best', 'perfect', 'awesome', 'brilliant', 'marvelous'
        ]
        
        negative_words = [
            'bad', 'terrible', 'awful', 'horrible', 'hate', 'dislike',
            'sad', 'angry', 'frustrated', 'disappointed', 'upset', 'worried',
            'worse', 'worst', 'suck', 'stupid', 'annoying', 'disgusting'
        ]
        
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
            # High-risk indicators
            high_risk_conditions = ['suicidal_ideation', 'self_harm', 'panic_attack']
            high_risk_score = max([mental_indicators.get(condition, 0) for condition in high_risk_conditions])
            
            # Medium-risk indicators
            medium_risk_conditions = ['depression', 'extreme_stress', 'hopelessness', 'dissociation']
            medium_risk_score = max([mental_indicators.get(condition, 0) for condition in medium_risk_conditions])
            
            # Emotional distress score
            distress_emotions = ['sadness', 'anger', 'fear']
            emotional_distress = sum([emotions.get(emotion, 0) for emotion in distress_emotions])
            
            # Overall risk calculation
            overall_risk = (
                high_risk_score * 0.5 +
                medium_risk_score * 0.3 +
                emotional_distress * 0.2
            )
            
            # Sentiment influence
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
            return {
                'high_risk': 0.1, 'medium_risk': 0.2, 'emotional_distress': 0.2,
                'overall_risk': 0.2, 'immediate_intervention': False,
                'professional_help_recommended': False
            }
            
    def calculate_confidence(self, text: str, features: Dict) -> float:
        """Calculate confidence in text analysis"""
        try:
            confidence = 1.0
            
            # Reduce confidence for very short text
            word_count = features.get('word_count', 0)
            if word_count < 5:
                confidence *= 0.3
            elif word_count < 10:
                confidence *= 0.6
            elif word_count < 20:
                confidence *= 0.8
                
            # Reduce confidence if models not loaded
            if not self.models_loaded:
                confidence *= 0.7
                
            # Increase confidence for longer, more detailed text
            if word_count > 50:
                confidence = min(confidence * 1.2, 1.0)
                
            return min(max(confidence, 0.1), 1.0)
            
        except Exception:
            return 0.5
            
    def get_neutral_text_results(self) -> Dict:
        """Return neutral text analysis results"""
        return {
            'emotions': {
                'joy': 0.15, 'sadness': 0.15, 'anger': 0.1,
                'fear': 0.1, 'surprise': 0.1, 'disgust': 0.05,
                'neutral': 0.35
            },
            'mental_indicators': {
                'depression': 0.1, 'anxiety': 0.1, 'suicidal_ideation': 0.0,
                'self_harm': 0.0, 'panic_attack': 0.0, 'anger': 0.05,
                'hopelessness': 0.05, 'dissociation': 0.0,
                'emotional_numbness': 0.05, 'extreme_stress': 0.1
            },
            'sentiment': {'positive': 0.3, 'negative': 0.3, 'neutral': 0.4},
            'risk_scores': {
                'high_risk': 0.0, 'medium_risk': 0.1, 'emotional_distress': 0.2,
                'overall_risk': 0.1, 'immediate_intervention': False,
                'professional_help_recommended': False
            },
            'text_features': {},
            'confidence': 0.0
        }
        
    def get_analysis_summary(self, num_entries: int = 10) -> Dict:
        """Get summary of recent text analyses"""
        if not self.analysis_history:
            return {'error': 'No analysis history available'}
            
        recent_entries = list(self.analysis_history)[-num_entries:]
        
        # Calculate averages
        avg_emotions = {}
        avg_mental_indicators = {}
        avg_risk_scores = {}
        
        for entry in recent_entries:
            for emotion, score in entry['emotions'].items():
                avg_emotions[emotion] = avg_emotions.get(emotion, 0) + score
                
            for indicator, score in entry['mental_indicators'].items():
                avg_mental_indicators[indicator] = avg_mental_indicators.get(indicator, 0) + score
                
            for risk, score in entry['risk_scores'].items():
                if isinstance(score, (int, float)):
                    avg_risk_scores[risk] = avg_risk_scores.get(risk, 0) + score
                    
        # Normalize averages
        num_entries = len(recent_entries)
        avg_emotions = {k: v / num_entries for k, v in avg_emotions.items()}
        avg_mental_indicators = {k: v / num_entries for k, v in avg_mental_indicators.items()}
        avg_risk_scores = {k: v / num_entries for k, v in avg_risk_scores.items()}
        
        return {
            'num_analyzed_texts': num_entries,
            'average_emotions': avg_emotions,
            'average_mental_indicators': avg_mental_indicators,
            'average_risk_scores': avg_risk_scores,
            'trend_analysis': self.analyze_trends(recent_entries)
        }
        
    def analyze_trends(self, entries: List[Dict]) -> Dict:
        """Analyze trends in text analysis over time"""
        if len(entries) < 3:
            return {'insufficient_data': True}
            
        # Analyze trend in overall risk
        risk_scores = [entry['risk_scores']['overall_risk'] for entry in entries]
        
        # Simple trend analysis
        if len(risk_scores) >= 3:
            recent_avg = np.mean(risk_scores[-3:])
            earlier_avg = np.mean(risk_scores[:-3]) if len(risk_scores) > 3 else risk_scores[0]
            
            trend_direction = 'increasing' if recent_avg > earlier_avg else 'decreasing'
            trend_magnitude = abs(recent_avg - earlier_avg)
            
            return {
                'risk_trend_direction': trend_direction,
                'risk_trend_magnitude': trend_magnitude,
                'current_risk_level': recent_avg,
                'needs_attention': recent_avg > 0.6 or (trend_direction == 'increasing' and trend_magnitude > 0.2)
            }
        else:
            return {'insufficient_data': True}
