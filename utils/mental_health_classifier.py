import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque, defaultdict
import time

class MentalHealthClassifier:
    def __init__(self):
        """Initialize mental health classification system"""
        self.mental_health_states = [
            'suicidal_ideation', 'self_harm', 'panic_attack', 'extreme_anger',
            'anxiety', 'aggression', 'hopelessness', 'dissociation',
            'emotional_numbness', 'depressive_episode', 'severe_depression',
            'acute_stress', 'psychotic_episode', 'manic_episode', 'paranoia'
        ]
        
        self.risk_levels = {
            'suicidal_ideation': 'critical', 'self_harm': 'critical', 
            'panic_attack': 'high', 'extreme_anger': 'high', 'anxiety': 'medium',
            'aggression': 'high', 'hopelessness': 'high', 'dissociation': 'medium',
            'emotional_numbness': 'medium', 'depressive_episode': 'high',
            'severe_depression': 'high', 'acute_stress': 'medium',
            'psychotic_episode': 'critical', 'manic_episode': 'high', 'paranoia': 'medium'
        }
        
        self.state_feature_weights = self.initialize_feature_weights()
        self.classification_history = deque(maxlen=200)
        self.baseline_history = deque(maxlen=100)
        self.personal_thresholds = {}
        
    def initialize_feature_weights(self) -> Dict:
        """Initialize feature importance weights"""
        return {
            'suicidal_ideation': {
                'mental_depression': 0.25, 'mental_hopelessness': 0.25,
                'emotion_sadness': 0.15, 'mental_emotional_numbness': 0.15,
                'sentiment_negative': 0.1, 'risk_high_risk': 0.1
            },
            'self_harm': {
                'mental_self_harm': 0.3, 'mental_anger': 0.2,
                'emotion_anger': 0.15, 'mental_depression': 0.15,
                'mental_agitation': 0.1, 'sentiment_negative': 0.1
            },
            'panic_attack': {
                'mental_panic_attack': 0.3, 'mental_anxiety': 0.25,
                'emotion_fear': 0.2, 'mental_stress': 0.15, 'emotion_surprise': 0.1
            },
            'extreme_anger': {
                'mental_anger': 0.3, 'emotion_anger': 0.25,
                'mental_aggression': 0.2, 'mental_frustration': 0.15, 'mental_stress': 0.1
            },
            'anxiety': {
                'mental_anxiety': 0.3, 'emotion_fear': 0.2,
                'mental_stress': 0.2, 'mental_worry': 0.15,
                'emotion_surprise': 0.1, 'sentiment_negative': 0.05
            },
            'aggression': {
                'mental_aggression': 0.3, 'mental_anger': 0.25,
                'emotion_anger': 0.2, 'mental_frustration': 0.15, 'emotion_disgust': 0.1
            },
            'hopelessness': {
                'mental_hopelessness': 0.35, 'mental_depression': 0.25,
                'emotion_sadness': 0.2, 'sentiment_negative': 0.15,
                'mental_emotional_numbness': 0.05
            },
            'dissociation': {
                'mental_dissociation': 0.4, 'mental_emotional_numbness': 0.25,
                'mental_confusion': 0.15, 'emotion_neutral': 0.1, 'mental_fatigue': 0.1
            },
            'emotional_numbness': {
                'mental_emotional_numbness': 0.4, 'mental_depression': 0.25,
                'emotion_neutral': 0.15, 'mental_dissociation': 0.1, 'sentiment_neutral': 0.1
            },
            'depressive_episode': {
                'mental_depression': 0.3, 'emotion_sadness': 0.25,
                'mental_fatigue': 0.15, 'mental_hopelessness': 0.15,
                'sentiment_negative': 0.1, 'mental_emotional_numbness': 0.05
            },
            'severe_depression': {
                'mental_depression': 0.35, 'mental_hopelessness': 0.2,
                'emotion_sadness': 0.2, 'mental_fatigue': 0.1,
                'mental_emotional_numbness': 0.1, 'sentiment_negative': 0.05
            },
            'acute_stress': {
                'mental_stress': 0.3, 'mental_anxiety': 0.2,
                'mental_overwhelm': 0.2, 'emotion_fear': 0.15,
                'mental_tension': 0.1, 'sentiment_negative': 0.05
            },
            'psychotic_episode': {
                'mental_confusion': 0.25, 'mental_paranoia': 0.25,
                'mental_dissociation': 0.2, 'mental_agitation': 0.15,
                'emotion_fear': 0.1, 'sentiment_negative': 0.05
            },
            'manic_episode': {
                'emotion_excitement': 0.25, 'mental_agitation': 0.25,
                'emotion_happiness': 0.2, 'mental_hyperactivity': 0.15,
                'mental_impulsivity': 0.1, 'sentiment_positive': 0.05
            },
            'paranoia': {
                'mental_paranoia': 0.3, 'mental_suspicion': 0.25,
                'emotion_fear': 0.2, 'mental_anxiety': 0.15, 'mental_hypervigilance': 0.1
            }
        }
        
    def classify_states(self, fused_features: Dict) -> Dict:
        """Classify mental health states from fused multimodal features"""
        try:
            if not fused_features:
                return self.get_default_classification()
                
            raw_scores = self.calculate_raw_state_scores(fused_features)
            smoothed_scores = self.apply_temporal_smoothing(raw_scores)
            final_scores = self.normalize_scores(smoothed_scores)
            
            self.classification_history.append({
                'timestamp': time.time(),
                'raw_scores': raw_scores.copy(),
                'final_scores': final_scores.copy(),
                'features': fused_features.copy()
            })
            
            return final_scores
        except Exception as e:
            print(f"Classification error: {e}")
            return self.get_default_classification()
            
    def calculate_raw_state_scores(self, fused_features: Dict) -> Dict:
        """Calculate raw classification scores"""
        state_scores = {}
        for state, feature_weights in self.state_feature_weights.items():
            state_score = 0.0
            total_weight = 0.0
            for feature_name, weight in feature_weights.items():
                if feature_name in fused_features:
                    feature_value = fused_features[feature_name]
                    state_score += weight * feature_value
                    total_weight += weight
            if total_weight > 0:
                state_scores[state] = min(state_score / total_weight, 1.0)
            else:
                state_scores[state] = 0.1
        state_scores = self.apply_contextual_adjustments(state_scores, fused_features)
        return state_scores
        
    def apply_contextual_adjustments(self, state_scores: Dict, fused_features: Dict) -> Dict:
        """Apply contextual adjustments"""
        adjusted_scores = state_scores.copy()
        negative_sentiment = fused_features.get('sentiment_negative', 0.0)
        if negative_sentiment > 0.7:
            boost_factor = (negative_sentiment - 0.7) * 0.5
            adjusted_scores['depressive_episode'] = min(adjusted_scores['depressive_episode'] + boost_factor, 1.0)
            adjusted_scores['hopelessness'] = min(adjusted_scores['hopelessness'] + boost_factor, 1.0)
        
        stress_level = fused_features.get('mental_stress', 0.0)
        if stress_level > 0.6:
            boost_factor = (stress_level - 0.6) * 0.3
            adjusted_scores['anxiety'] = min(adjusted_scores['anxiety'] + boost_factor, 1.0)
            adjusted_scores['panic_attack'] = min(adjusted_scores['panic_attack'] + boost_factor * 0.8, 1.0)
        
        anger_level = fused_features.get('emotion_anger', 0.0)
        if anger_level > 0.5:
            boost_factor = (anger_level - 0.5) * 0.4
            adjusted_scores['aggression'] = min(adjusted_scores['aggression'] + boost_factor, 1.0)
            adjusted_scores['extreme_anger'] = min(adjusted_scores['extreme_anger'] + boost_factor, 1.0)
        
        return adjusted_scores
        
    def apply_temporal_smoothing(self, current_scores: Dict) -> Dict:
        """Apply temporal smoothing"""
        if len(self.classification_history) < 2:
            return current_scores
        recent_scores = [entry['final_scores'] for entry in self.classification_history[-3:]]
        smoothed_scores = {}
        for state in current_scores:
            recent_values = [current_scores[state]]
            for scores in recent_scores:
                if state in scores:
                    recent_values.append(scores[state])
            weights = np.array([0.5, 0.3, 0.2])[:len(recent_values)]
            weights = weights / np.sum(weights)
            smoothed_scores[state] = np.average(recent_values, weights=weights)
        return smoothed_scores
        
    def normalize_scores(self, scores: Dict) -> Dict:
        """Normalize scores"""
        normalized_scores = {}
        for state, score in scores.items():
            normalized_score = min(max(score, 0.0), 1.0)
            normalized_scores[state] = normalized_score
        return normalized_scores
        
    def assess_risk(self, mental_states: Dict) -> Dict:
        """Assess overall risk levels"""
        try:
            critical_risk = self.calculate_critical_risk(mental_states)
            high_risk = self.calculate_high_risk(mental_states)
            medium_risk = self.calculate_medium_risk(mental_states)
            overall_risk = critical_risk * 0.6 + high_risk * 0.3 + medium_risk * 0.1
            
            risk_assessment = {
                'critical_risk': critical_risk,
                'high_risk': high_risk,
                'medium_risk': medium_risk,
                'overall_risk': min(overall_risk, 1.0),
                'immediate_intervention_needed': critical_risk > 0.6,
                'professional_help_recommended': overall_risk > 0.4,
                'monitoring_recommended': overall_risk > 0.2
            }
            risk_assessment.update(self.calculate_specific_risks(mental_states))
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
        self_harm_indicators = ['self_harm', 'suicidal_ideation', 'extreme_anger', 'hopelessness']
        self_harm_scores = [mental_states.get(state, 0.0) for state in self_harm_indicators]
        specific_risks['self_harm_risk'] = max(self_harm_scores) if self_harm_scores else 0.0
        
        suicide_indicators = ['suicidal_ideation', 'severe_depression', 'hopelessness']
        suicide_scores = [mental_states.get(state, 0.0) for state in suicide_indicators]
        specific_risks['suicide_risk'] = max(suicide_scores) if suicide_scores else 0.0
        
        return specific_risks
        
    def get_default_classification(self) -> Dict:
        """Return default classification"""
        return {state: 0.1 for state in self.mental_health_states}
        
    def get_default_risk_assessment(self) -> Dict:
        """Return default risk assessment"""
        return {
            'critical_risk': 0.0, 'high_risk': 0.1, 'medium_risk': 0.2,
            'overall_risk': 0.1, 'immediate_intervention_needed': False,
            'professional_help_recommended': False, 'monitoring_recommended': True,
            'self_harm_risk': 0.0, 'suicide_risk': 0.0
        }
