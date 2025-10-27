import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque, defaultdict
import time
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

class MentalHealthClassifier:
    def __init__(self):
        """Initialize mental health classification system"""
        
        # Define the 10+ psychological states to classify
        self.mental_health_states = [
            'suicidal_ideation',
            'self_harm', 
            'panic_attack',
            'extreme_anger',
            'anxiety',
            'aggression',
            'hopelessness',
            'dissociation',
            'emotional_numbness',
            'depressive_episode',
            'severe_depression',
            'acute_stress',
            'psychotic_episode',
            'manic_episode',
            'paranoia'
        ]
        
        # Risk levels for each state
        self.risk_levels = {
            'suicidal_ideation': 'critical',
            'self_harm': 'critical', 
            'panic_attack': 'high',
            'extreme_anger': 'high',
            'anxiety': 'medium',
            'aggression': 'high',
            'hopelessness': 'high',
            'dissociation': 'medium',
            'emotional_numbness': 'medium',
            'depressive_episode': 'high',
            'severe_depression': 'high',
            'acute_stress': 'medium',
            'psychotic_episode': 'critical',
            'manic_episode': 'high',
            'paranoia': 'medium'
        }
        
        # Feature weights for each mental health state
        self.state_feature_weights = self.initialize_feature_weights()
        
        # Threshold values for classification
        self.classification_thresholds = {
            'suicidal_ideation': 0.6,
            'self_harm': 0.6,
            'panic_attack': 0.7,
            'extreme_anger': 0.75,
            'anxiety': 0.5,
            'aggression': 0.6,
            'hopelessness': 0.65,
            'dissociation': 0.6,
            'emotional_numbness': 0.55,
            'depressive_episode': 0.6,
            'severe_depression': 0.65,
            'acute_stress': 0.7,
            'psychotic_episode': 0.8,
            'manic_episode': 0.75,
            'paranoia': 0.7
        }
        
        # Personalized baseline tracking
        self.baseline_history = deque(maxlen=100)
        self.personal_thresholds = {}
        self.adaptation_rate = 0.1
        
        # Classification history for temporal patterns
        self.classification_history = deque(maxlen=200)
        
        # Risk assessment weights
        self.risk_weights = {
            'critical': 1.0,
            'high': 0.8,
            'medium': 0.5,
            'low': 0.2
        }
        
    def initialize_feature_weights(self) -> Dict:
        """Initialize feature importance weights for each mental health state"""
        return {
            'suicidal_ideation': {
                'mental_depression': 0.25,
                'mental_hopelessness': 0.25,
                'emotion_sadness': 0.15,
                'mental_emotional_numbness': 0.15,
                'sentiment_negative': 0.1,
                'risk_high_risk': 0.1
            },
            'self_harm': {
                'mental_self_harm': 0.3,
                'mental_anger': 0.2,
                'emotion_anger': 0.15,
                'mental_depression': 0.15,
                'mental_agitation': 0.1,
                'sentiment_negative': 0.1
            },
            'panic_attack': {
                'mental_panic_attack': 0.3,
                'mental_anxiety': 0.25,
                'emotion_fear': 0.2,
                'mental_stress': 0.15,
                'emotion_surprise': 0.1
            },
            'extreme_anger': {
                'mental_anger': 0.3,
                'emotion_anger': 0.25,
                'mental_aggression': 0.2,
                'mental_frustration': 0.15,
                'mental_stress': 0.1
            },
            'anxiety': {
                'mental_anxiety': 0.3,
                'emotion_fear': 0.2,
                'mental_stress': 0.2,
                'mental_worry': 0.15,
                'emotion_surprise': 0.1,
                'sentiment_negative': 0.05
            },
            'aggression': {
                'mental_aggression': 0.3,
                'mental_anger': 0.25,
                'emotion_anger': 0.2,
                'mental_frustration': 0.15,
                'emotion_disgust': 0.1
            },
            'hopelessness': {
                'mental_hopelessness': 0.35,
                'mental_depression': 0.25,
                'emotion_sadness': 0.2,
                'sentiment_negative': 0.15,
                'mental_emotional_numbness': 0.05
            },
            'dissociation': {
                'mental_dissociation': 0.4,
                'mental_emotional_numbness': 0.25,
                'mental_confusion': 0.15,
                'emotion_neutral': 0.1,
                'mental_fatigue': 0.1
            },
            'emotional_numbness': {
                'mental_emotional_numbness': 0.4,
                'mental_depression': 0.25,
                'emotion_neutral': 0.15,
                'mental_dissociation': 0.1,
                'sentiment_neutral': 0.1
            },
            'depressive_episode': {
                'mental_depression': 0.3,
                'emotion_sadness': 0.25,
                'mental_fatigue': 0.15,
                'mental_hopelessness': 0.15,
                'sentiment_negative': 0.1,
                'mental_emotional_numbness': 0.05
            },
            'severe_depression': {
                'mental_depression': 0.35,
                'mental_hopelessness': 0.2,
                'emotion_sadness': 0.2,
                'mental_fatigue': 0.1,
                'mental_emotional_numbness': 0.1,
                'sentiment_negative': 0.05
            },
            'acute_stress': {
                'mental_stress': 0.3,
                'mental_anxiety': 0.2,
                'mental_overwhelm': 0.2,
                'emotion_fear': 0.15,
                'mental_tension': 0.1,
                'sentiment_negative': 0.05
            },
            'psychotic_episode': {
                'mental_confusion': 0.25,
                'mental_paranoia': 0.25,
                'mental_dissociation': 0.2,
                'mental_agitation': 0.15,
                'emotion_fear': 0.1,
                'sentiment_negative': 0.05
            },
            'manic_episode': {
                'emotion_excitement': 0.25,
                'mental_agitation': 0.25,
                'emotion_happiness': 0.2,
                'mental_hyperactivity': 0.15,
                'mental_impulsivity': 0.1,
                'sentiment_positive': 0.05
            },
            'paranoia': {
                'mental_paranoia': 0.3,
                'mental_suspicion': 0.25,
                'emotion_fear': 0.2,
                'mental_anxiety': 0.15,
                'mental_hypervigilance': 0.1
            }
        }
        
    def classify_states(self, fused_features: Dict) -> Dict:
        """
        Classify mental health states from fused multimodal features
        
        Args:
            fused_features: Dictionary of fused features from multimodal fusion
            
        Returns:
            Dictionary with confidence scores for each mental health state
        """
        try:
            if not fused_features:
                return self.get_default_classification()
                
            # Calculate raw scores for each state
            raw_scores = self.calculate_raw_state_scores(fused_features)
            
            # Apply personalized thresholds if available
            adjusted_scores = self.apply_personalized_thresholds(raw_scores)
            
            # Apply temporal smoothing
            smoothed_scores = self.apply_temporal_smoothing(adjusted_scores)
            
            # Normalize and validate scores
            final_scores = self.normalize_scores(smoothed_scores)
            
            # Store classification in history
            self.classification_history.append({
                'timestamp': time.time(),
                'raw_scores': raw_scores.copy(),
                'final_scores': final_scores.copy(),
                'features': fused_features.copy()
            })
            
            # Update baseline if needed
            self.update_baseline(final_scores, fused_features)
            
            return final_scores
            
        except Exception as e:
            print(f"Classification error: {e}")
            return self.get_default_classification()
            
    def calculate_raw_state_scores(self, fused_features: Dict) -> Dict:
        """Calculate raw classification scores for each mental health state"""
        state_scores = {}
        
        for state, feature_weights in self.state_feature_weights.items():
            state_score = 0.0
            total_weight = 0.0
            
            for feature_name, weight in feature_weights.items():
                if feature_name in fused_features:
                    feature_value = fused_features[feature_name]
                    state_score += weight * feature_value
                    total_weight += weight
                    
            # Normalize by total weight used
            if total_weight > 0:
                state_scores[state] = min(state_score / total_weight, 1.0)
            else:
                state_scores[state] = 0.1  # Default low score
                
        # Add contextual adjustments
        state_scores = self.apply_contextual_adjustments(state_scores, fused_features)
        
        return state_scores
        
    def apply_contextual_adjustments(self, state_scores: Dict, fused_features: Dict) -> Dict:
        """Apply contextual adjustments based on feature combinations"""
        adjusted_scores = state_scores.copy()
        
        # High negative sentiment boosts depression-related states
        negative_sentiment = fused_features.get('sentiment_negative', 0.0)
        if negative_sentiment > 0.7:
            boost_factor = (negative_sentiment - 0.7) * 0.5
            adjusted_scores['depressive_episode'] = min(adjusted_scores['depressive_episode'] + boost_factor, 1.0)
            adjusted_scores['hopelessness'] = min(adjusted_scores['hopelessness'] + boost_factor, 1.0)
            
        # High stress indicators boost anxiety and panic
        stress_level = fused_features.get('mental_stress', 0.0)
        if stress_level > 0.6:
            boost_factor = (stress_level - 0.6) * 0.3
            adjusted_scores['anxiety'] = min(adjusted_scores['anxiety'] + boost_factor, 1.0)
            adjusted_scores['panic_attack'] = min(adjusted_scores['panic_attack'] + boost_factor * 0.8, 1.0)
            
        # High anger emotion boosts aggression and extreme anger
        anger_level = fused_features.get('emotion_anger', 0.0)
        if anger_level > 0.5:
            boost_factor = (anger_level - 0.5) * 0.4
            adjusted_scores['aggression'] = min(adjusted_scores['aggression'] + boost_factor, 1.0)
            adjusted_scores['extreme_anger'] = min(adjusted_scores['extreme_anger'] + boost_factor, 1.0)
            
        # Low emotional expression suggests numbness or dissociation
        emotion_variance = self.calculate_emotion_variance(fused_features)
        if emotion_variance < 0.2:
            adjusted_scores['emotional_numbness'] = min(adjusted_scores['emotional_numbness'] + 0.2, 1.0)
            adjusted_scores['dissociation'] = min(adjusted_scores['dissociation'] + 0.15, 1.0)
            
        # Combination patterns for critical states
        depression_level = fused_features.get('mental_depression', 0.0)
        hopelessness_level = fused_features.get('mental_hopelessness', 0.0)
        
        if depression_level > 0.7 and hopelessness_level > 0.6:
            # High risk combination for suicidal ideation
            risk_boost = min((depression_level + hopelessness_level - 1.3) * 0.5, 0.3)
            adjusted_scores['suicidal_ideation'] = min(adjusted_scores['suicidal_ideation'] + risk_boost, 1.0)
            
        return adjusted_scores
        
    def calculate_emotion_variance(self, fused_features: Dict) -> float:
        """Calculate variance in emotional expressions"""
        emotion_features = [k for k in fused_features.keys() if k.startswith('emotion_')]
        if len(emotion_features) < 2:
            return 0.5  # Default moderate variance
            
        emotion_values = [fused_features[feature] for feature in emotion_features]
        return np.var(emotion_values)
        
    def apply_personalized_thresholds(self, raw_scores: Dict) -> Dict:
        """Apply personalized thresholds based on individual baseline"""
        if not self.personal_thresholds:
            return raw_scores
            
        adjusted_scores = {}
        for state, score in raw_scores.items():
            if state in self.personal_thresholds:
                personal_threshold = self.personal_thresholds[state]
                # Adjust score relative to personal baseline
                adjusted_score = score / (personal_threshold + 0.1)  # Avoid division by zero
                adjusted_scores[state] = min(adjusted_score, 1.0)
            else:
                adjusted_scores[state] = score
                
        return adjusted_scores
        
    def apply_temporal_smoothing(self, current_scores: Dict) -> Dict:
        """Apply temporal smoothing to reduce noise in classifications"""
        if len(self.classification_history) < 2:
            return current_scores
            
        # Get recent scores for smoothing
        recent_scores = [entry['final_scores'] for entry in self.classification_history[-3:]]
        smoothed_scores = {}
        
        for state in current_scores:
            # Collect recent values for this state
            recent_values = [current_scores[state]]
            for scores in recent_scores:
                if state in scores:
                    recent_values.append(scores[state])
                    
            # Apply weighted average (more weight to recent values)
            weights = np.array([0.5, 0.3, 0.2])[:len(recent_values)]
            weights = weights / np.sum(weights)
            
            smoothed_scores[state] = np.average(recent_values, weights=weights)
            
        return smoothed_scores
        
    def normalize_scores(self, scores: Dict) -> Dict:
        """Normalize and validate classification scores"""
        normalized_scores = {}
        
        for state, score in scores.items():
            # Ensure score is in valid range
            normalized_score = min(max(score, 0.0), 1.0)
            
            # Apply classification threshold
            threshold = self.classification_thresholds.get(state, 0.5)
            if normalized_score < threshold * 0.3:  # Very low confidence
                normalized_score = max(normalized_score, 0.05)  # Minimum non-zero value
                
            normalized_scores[state] = normalized_score
            
        return normalized_scores
        
    def assess_risk(self, mental_states: Dict) -> Dict:
        """
        Assess overall risk levels based on mental health state classifications
        
        Args:
            mental_states: Dictionary of mental health state confidence scores
            
        Returns:
            Dictionary with various risk assessments
        """
        try:
            risk_assessment = {}
            
            # Calculate risk by category
            critical_risk = self.calculate_critical_risk(mental_states)
            high_risk = self.calculate_high_risk(mental_states)
            medium_risk = self.calculate_medium_risk(mental_states)
            
            # Overall risk score (weighted combination)
            overall_risk = (
                critical_risk * 0.6 +
                high_risk * 0.3 +
                medium_risk * 0.1
            )
            
            risk_assessment.update({
                'critical_risk': critical_risk,
                'high_risk': high_risk,
                'medium_risk': medium_risk,
                'overall_risk': min(overall_risk, 1.0),
                'immediate_intervention_needed': critical_risk > 0.6,
                'professional_help_recommended': overall_risk > 0.4,
                'monitoring_recommended': overall_risk > 0.2
            })
            
            # Specific risk indicators
            risk_assessment.update(self.calculate_specific_risks(mental_states))
            
            # Temporal risk trends
            risk_assessment.update(self.calculate_risk_trends())
            
            return risk_assessment
            
        except Exception as e:
            print(f"Risk assessment error: {e}")
            return self.get_default_risk_assessment()
            
    def calculate_critical_risk(self, mental_states: Dict) -> float:
        """Calculate critical risk level"""
        critical_states = ['suicidal_ideation', 'self_harm', 'psychotic_episode']
        critical_scores = [mental_states.get(state, 0.0) for state in critical_states]
        return max(critical_scores) if critical_scores else 0.0
        
    def calculate_high_risk(self, mental_states: Dict) -> float:
        """Calculate high risk level"""
        high_risk_states = [
            'panic_attack', 'extreme_anger', 'aggression', 'hopelessness',
            'depressive_episode', 'severe_depression', 'manic_episode'
        ]
        high_risk_scores = [mental_states.get(state, 0.0) for state in high_risk_states]
        return max(high_risk_scores) if high_risk_scores else 0.0
        
    def calculate_medium_risk(self, mental_states: Dict) -> float:
        """Calculate medium risk level"""
        medium_risk_states = [
            'anxiety', 'dissociation', 'emotional_numbness', 'acute_stress', 'paranoia'
        ]
        medium_risk_scores = [mental_states.get(state, 0.0) for state in medium_risk_states]
        return np.mean(medium_risk_scores) if medium_risk_scores else 0.0
        
    def calculate_specific_risks(self, mental_states: Dict) -> Dict:
        """Calculate specific risk indicators"""
        specific_risks = {}
        
        # Self-harm risk
        self_harm_indicators = ['self_harm', 'suicidal_ideation', 'extreme_anger', 'hopelessness']
        self_harm_scores = [mental_states.get(state, 0.0) for state in self_harm_indicators]
        specific_risks['self_harm_risk'] = max(self_harm_scores) if self_harm_scores else 0.0
        
        # Suicide risk
        suicide_indicators = ['suicidal_ideation', 'severe_depression', 'hopelessness']
        suicide_scores = [mental_states.get(state, 0.0) for state in suicide_indicators]
        specific_risks['suicide_risk'] = max(suicide_scores) if suicide_scores else 0.0
        
        # Violence risk
        violence_indicators = ['extreme_anger', 'aggression', 'manic_episode']
        violence_scores = [mental_states.get(state, 0.0) for state in violence_indicators]
        specific_risks['violence_risk'] = max(violence_scores) if violence_scores else 0.0
        
        # Crisis risk (immediate intervention needed)
        crisis_indicators = ['suicidal_ideation', 'self_harm', 'psychotic_episode', 'panic_attack']
        crisis_scores = [mental_states.get(state, 0.0) for state in crisis_indicators]
        specific_risks['crisis_risk'] = max(crisis_scores) if crisis_scores else 0.0
        
        return specific_risks
        
    def calculate_risk_trends(self) -> Dict:
        """Calculate risk trends over time"""
        trends = {'trend_analysis_available': False}
        
        if len(self.classification_history) < 5:
            return trends
            
        # Get recent risk assessments
        recent_entries = list(self.classification_history)[-10:]
        
        # Calculate trend for overall risk
        risk_timeline = []
        for entry in recent_entries:
            # Calculate historical overall risk
            states = entry['final_scores']
            critical_risk = self.calculate_critical_risk(states)
            high_risk = self.calculate_high_risk(states)
            medium_risk = self.calculate_medium_risk(states)
            overall_risk = critical_risk * 0.6 + high_risk * 0.3 + medium_risk * 0.1
            risk_timeline.append(overall_risk)
            
        if len(risk_timeline) >= 5:
            # Calculate trend slope
            x = np.arange(len(risk_timeline))
            slope = np.polyfit(x, risk_timeline, 1)[0]
            
            trends.update({
                'trend_analysis_available': True,
                'risk_trend_slope': slope,
                'risk_trend_direction': 'increasing' if slope > 0.02 else 'decreasing' if slope < -0.02 else 'stable',
                'current_risk_level': risk_timeline[-1],
                'risk_acceleration': slope > 0.05,  # Rapid increase
                'improvement_trend': slope < -0.05  # Rapid decrease
            })
            
        return trends
        
    def update_baseline(self, current_scores: Dict, features: Dict):
        """Update personalized baseline model"""
        # Store current assessment for baseline calculation
        self.baseline_history.append({
            'timestamp': time.time(),
            'scores': current_scores.copy(),
            'features': features.copy()
        })
        
        # Update personal thresholds if we have enough history
        if len(self.baseline_history) >= 10:
            self.calculate_personal_thresholds()
            
    def calculate_personal_thresholds(self):
        """Calculate personalized thresholds based on individual patterns"""
        if len(self.baseline_history) < 10:
            return
            
        # Calculate running averages for each state
        recent_entries = list(self.baseline_history)[-20:]  # Last 20 entries
        
        for state in self.mental_health_states:
            scores = [entry['scores'].get(state, 0.0) for entry in recent_entries]
            
            if scores:
                baseline_mean = np.mean(scores)
                baseline_std = np.std(scores)
                
                # Set personal threshold as mean + 1.5 * std
                personal_threshold = baseline_mean + 1.5 * baseline_std
                
                # Adapt existing threshold or set new one
                if state in self.personal_thresholds:
                    # Gradual adaptation
                    old_threshold = self.personal_thresholds[state]
                    new_threshold = (1 - self.adaptation_rate) * old_threshold + self.adaptation_rate * personal_threshold
                    self.personal_thresholds[state] = new_threshold
                else:
                    self.personal_thresholds[state] = personal_threshold
                    
    def get_classification_summary(self) -> Dict:
        """Get summary of recent classifications and patterns"""
        if not self.classification_history:
            return {'error': 'No classification history available'}
            
        recent_entries = list(self.classification_history)[-20:]
        
        # Calculate state frequency
        state_frequencies = defaultdict(int)
        for entry in recent_entries:
            for state, score in entry['final_scores'].items():
                if score > self.classification_thresholds.get(state, 0.5):
                    state_frequencies[state] += 1
                    
        # Most frequent states
        most_frequent_states = sorted(state_frequencies.items(), key=lambda x: x[1], reverse=True)[:5]
        
        # Calculate average scores
        avg_scores = defaultdict(float)
        for entry in recent_entries:
            for state, score in entry['final_scores'].items():
                avg_scores[state] += score
                
        for state in avg_scores:
            avg_scores[state] /= len(recent_entries)
            
        return {
            'num_classifications': len(recent_entries),
            'most_frequent_states': most_frequent_states,
            'average_scores': dict(avg_scores),
            'personal_thresholds_active': len(self.personal_thresholds) > 0,
            'baseline_entries': len(self.baseline_history)
        }
        
    def get_default_classification(self) -> Dict:
        """Return default classification when processing fails"""
        return {state: 0.05 for state in self.mental_health_states}
        
    def get_default_risk_assessment(self) -> Dict:
        """Return default risk assessment when processing fails"""
        return {
            'critical_risk': 0.0,
            'high_risk': 0.1,
            'medium_risk': 0.2,
            'overall_risk': 0.1,
            'immediate_intervention_needed': False,
            'professional_help_recommended': False,
            'monitoring_recommended': True,
            'self_harm_risk': 0.0,
            'suicide_risk': 0.0,
            'violence_risk': 0.0,
            'crisis_risk': 0.0,
            'trend_analysis_available': False
        }
        
    def export_model_state(self) -> Dict:
        """Export current model state for backup/transfer"""
        return {
            'personal_thresholds': self.personal_thresholds.copy(),
            'baseline_history': list(self.baseline_history),
            'classification_history': list(self.classification_history)[-50:],  # Last 50 entries
            'adaptation_rate': self.adaptation_rate
        }
        
    def import_model_state(self, state_data: Dict):
        """Import previously saved model state"""
        try:
            if 'personal_thresholds' in state_data:
                self.personal_thresholds = state_data['personal_thresholds']
                
            if 'baseline_history' in state_data:
                self.baseline_history = deque(state_data['baseline_history'], maxlen=100)
                
            if 'classification_history' in state_data:
                self.classification_history = deque(state_data['classification_history'], maxlen=200)
                
            if 'adaptation_rate' in state_data:
                self.adaptation_rate = state_data['adaptation_rate']
                
        except Exception as e:
            print(f"Error importing model state: {e}")
