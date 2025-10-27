from aiohttp_retry import Dict
import streamlit as st
import cv2
import numpy as np
import time
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import deque
import random
import io
import os

# Page configuration
st.set_page_config(
    page_title="NeuroCare AI - Mental Health Monitor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Mock analyzers to replace heavy TensorFlow models
class MockFacialAnalyzer:
    def analyze_frame(self, image):
        # Return mock facial analysis data
        return {
            'emotions': {
                'happy': random.uniform(0, 1),
                'sad': random.uniform(0, 1),
                'angry': random.uniform(0, 1),
                'surprised': random.uniform(0, 1),
                'neutral': random.uniform(0, 1)
            },
            'arousal': random.uniform(0, 1),
            'valence': random.uniform(0, 1),
            'attention_level': random.uniform(0, 1)
        }

class MockVoiceAnalyzer:
    def analyze_audio(self, audio_bytes):
        # Return mock voice analysis data
        return {
            'pitch_variability': random.uniform(0, 1),
            'speech_rate': random.uniform(0, 1),
            'volume_stability': random.uniform(0, 1),
            'voice_quality': random.uniform(0, 1),
            'sentiment_score': random.uniform(-1, 1)
        }

class MockTextAnalyzer:
    def analyze_text(self, text):
        # Simple text analysis without heavy ML
        word_count = len(text.split())
        sentiment = self.simple_sentiment_analysis(text)
        
        return {
            'sentiment': sentiment,
            'anxiety_indicators': len([w for w in text.lower().split() 
                                     if w in ['worried', 'anxious', 'scared', 'nervous', 'afraid', 'panic']]) / max(word_count, 1),
            'depression_indicators': len([w for w in text.lower().split() 
                                        if w in ['sad', 'hopeless', 'empty', 'tired', 'worthless', 'guilty']]) / max(word_count, 1),
            'urgency_indicators': len([w for w in text.lower().split() 
                                     if w in ['help', 'emergency', 'urgent', 'now', 'immediately', 'crisis']]) / max(word_count, 1),
            'word_count': word_count
        }
    
    def simple_sentiment_analysis(self, text):
        positive_words = ['good', 'happy', 'great', 'excellent', 'wonderful', 'fine', 'okay', 'better', 'amazing', 'love']
        negative_words = ['bad', 'sad', 'terrible', 'awful', 'horrible', 'worst', 'depressed', 'hate', 'angry', 'upset']
        
        text_lower = text.lower()
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)
        
        if pos_count + neg_count == 0:
            return 0.5
        return pos_count / (pos_count + neg_count)

class MockMultimodalFusion:
    def fuse_modalities(self, modal_results):
        # Simple fusion without heavy computation
        fused = {}
        
        if 'face' in modal_results:
            face_data = modal_results['face']
            fused['emotional_arousal'] = face_data.get('arousal', 0.5)
            fused['emotional_valence'] = face_data.get('valence', 0.5)
        
        if 'voice' in modal_results:
            voice_data = modal_results['voice']
            fused['vocal_stress'] = 1 - voice_data.get('voice_quality', 0.5)
        
        if 'text' in modal_results:
            text_data = modal_results['text']
            fused['text_sentiment'] = text_data.get('sentiment', 0.5)
            fused['text_anxiety'] = text_data.get('anxiety_indicators', 0)
        
        return fused

class MockMentalHealthClassifier:
    def classify_states(self, fused_features):
        # Mock classification without heavy models
        base_states = {
            'calm': max(0.1, 1 - fused_features.get('emotional_arousal', 0.5)),
            'anxious': fused_features.get('text_anxiety', 0) * 0.8 + fused_features.get('vocal_stress', 0) * 0.2,
            'depressed': (1 - fused_features.get('emotional_valence', 0.5)) * 0.7 + (1 - fused_features.get('text_sentiment', 0.5)) * 0.3,
            'agitated': fused_features.get('emotional_arousal', 0.5) * 0.6,
            'focused': random.uniform(0.3, 0.8),
            'happy': fused_features.get('emotional_valence', 0.5) * fused_features.get('text_sentiment', 0.5),
            'stressed': (fused_features.get('vocal_stress', 0) + fused_features.get('emotional_arousal', 0.5)) / 2
        }
        
        # Normalize to sum to 1
        total = sum(base_states.values())
        return {k: v/total for k, v in base_states.items()}
    
    def assess_risk(self, mental_states):
        high_risk_states = ['anxious', 'depressed', 'agitated', 'stressed']
        risk_score = sum(mental_states.get(state, 0) for state in high_risk_states) / len(high_risk_states)
        
        return {
            'overall_risk': risk_score,
            'immediate_risk': mental_states.get('anxious', 0) * 0.3 + mental_states.get('agitated', 0) * 0.7,
            'long_term_risk': mental_states.get('depressed', 0) * 0.8 + mental_states.get('stressed', 0) * 0.2
        }

class NeuroCareApp:
    def __init__(self):
        self.initialize_components()
        self.initialize_session_state()
        
    def initialize_components(self):
        """Initialize all system components with mock analyzers"""
        self.facial_analyzer = MockFacialAnalyzer()
        self.voice_analyzer = MockVoiceAnalyzer()
        self.text_analyzer = MockTextAnalyzer()
        self.fusion_module = MockMultimodalFusion()
        self.mental_health_classifier = MockMentalHealthClassifier()
        
        # Performance tracking
        self.frame_counter = 0
        self.last_process_time = 0
        self.last_analytics_update = 0
        self.last_text = ""
        self.last_audio_time = 0
        
    def initialize_session_state(self):
        """Initialize Streamlit session state variables"""
        if 'monitoring_active' not in st.session_state:
            st.session_state.monitoring_active = False
        if 'selected_modalities' not in st.session_state:
            st.session_state.selected_modalities = ['face']
        if 'session_data' not in st.session_state:
            st.session_state.session_data = deque(maxlen=100)
        if 'risk_history' not in st.session_state:
            st.session_state.risk_history = deque(maxlen=50)
        if 'current_states' not in st.session_state:
            st.session_state.current_states = {}
        if 'alerts' not in st.session_state:
            st.session_state.alerts = deque(maxlen=20)
        if 'performance_mode' not in st.session_state:
            st.session_state.performance_mode = True
        if 'voice_enabled' not in st.session_state:
            st.session_state.voice_enabled = False
            
    def render_header(self):
        """Render the main application header"""
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 2rem; border-radius: 15px; color: white; margin-bottom: 2rem;">
            <h1 style="margin: 0; text-align: center;">🧠 NeuroCare AI</h1>
            <p style="margin: 0.5rem 0 0 0; text-align: center; opacity: 0.9;">
                Real-Time Multimodal Mental Health Monitoring System
            </p>
            <p style="margin: 0.5rem 0 0 0; text-align: center; opacity: 0.7; font-size: 0.9rem;">
                ⚡ Lightweight Demo Version - No Heavy AI Models
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    def render_sidebar(self):
        """Render the sidebar with controls"""
        with st.sidebar:
            st.header("🎛️ Control Panel")
            
            # Performance settings
            st.subheader("⚡ Performance Settings")
            st.session_state.performance_mode = st.checkbox(
                "Enable performance mode", 
                value=st.session_state.performance_mode,
                help="Reduces processing load for better performance"
            )
            
            # Modality selection
            st.subheader("📡 Input Modalities")
            modalities = st.multiselect(
                "Select analysis modes:",
                ["face", "voice", "text"],
                default=st.session_state.selected_modalities,
                help="Choose which input modalities to analyze"
            )
            st.session_state.selected_modalities = modalities
            
            # Voice input note
            if 'voice' in modalities:
                st.info("🎤 Voice: Use text input to simulate voice analysis")
            
            # Demo data options
            st.subheader("🎭 Demo Options")
            st.slider("Demo speed", 1, 10, 5, 
                     help="Adjust how quickly demo data updates", key="demo_speed")
            
            # Risk thresholds
            st.subheader("⚠️ Risk Thresholds")
            st.slider("High risk threshold", 0.5, 1.0, 0.8, 0.05, key="high_risk_threshold")
            st.slider("Medium risk threshold", 0.2, 0.8, 0.5, 0.05, key="medium_risk_threshold")
            
            # Session controls
            st.subheader("📊 Session Controls")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🟢 Start Monitoring", 
                           disabled=st.session_state.monitoring_active, 
                           use_container_width=True):
                    st.session_state.monitoring_active = True
                    st.rerun()
                    
            with col2:
                if st.button("🔴 Stop Monitoring", 
                           disabled=not st.session_state.monitoring_active, 
                           use_container_width=True):
                    st.session_state.monitoring_active = False
                    st.rerun()
                
            if st.button("🗑️ Clear Session Data", use_container_width=True):
                st.session_state.session_data.clear()
                st.session_state.risk_history.clear()
                st.session_state.alerts.clear()
                st.rerun()
                
            # Add demo data button
            if st.button("🎲 Add Demo Data", use_container_width=True):
                self.add_demo_data()
                
    def add_demo_data(self):
        """Add some demo data for testing"""
        for _ in range(5):
            timestamp = datetime.now() - timedelta(minutes=random.randint(1, 30))
            mental_states = {
                'calm': random.uniform(0.1, 0.9),
                'anxious': random.uniform(0.1, 0.9),
                'depressed': random.uniform(0.1, 0.9),
                'happy': random.uniform(0.1, 0.9),
                'stressed': random.uniform(0.1, 0.9)
            }
            
            session_entry = {
                'timestamp': timestamp,
                'mental_states': mental_states,
                'risk_scores': {'overall_risk': random.uniform(0.1, 0.9)},
                'modalities': random.sample(['face', 'voice', 'text'], random.randint(1, 3))
            }
            
            st.session_state.session_data.append(session_entry)
            st.session_state.risk_history.append({
                'timestamp': timestamp,
                'overall_risk': session_entry['risk_scores']['overall_risk']
            })
                
    def should_process_frame(self) -> bool:
        """Throttle frame processing to reduce lag"""
        current_time = time.time()
        
        # Process frames less frequently to reduce load
        delay = 1.0 if st.session_state.performance_mode else 0.5
            
        if current_time - self.last_process_time > delay:
            self.last_process_time = current_time
            return True
        
        return False
        
    def process_multimodal_input(self) -> Dict:
        """Process input from all selected modalities with minimal lag"""
        if not self.should_process_frame():
            return {}
            
        modal_results = {}
        
        # Facial analysis - lightweight
        if 'face' in st.session_state.selected_modalities:
            try:
                camera_input = st.camera_input("📷 Camera Feed", key="camera")
                if camera_input:
                    # Minimal image processing
                    image_bytes = camera_input.read()
                    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
                    
                    if image is not None:
                        # Use very small image for processing
                        small_image = cv2.resize(image, (160, 120))
                        facial_results = self.facial_analyzer.analyze_frame(small_image)
                        modal_results['face'] = facial_results
            except Exception as e:
                st.warning(f"Camera unavailable: {str(e)}")
                
        # Voice analysis - mock only (using text input as simulation)
        if 'voice' in st.session_state.selected_modalities:
            try:
                # Since audio_input doesn't exist, we'll simulate voice input with text
                st.info("🎤 Voice analysis: Speaking will be simulated through text")
                voice_text = st.text_input("Simulate voice input (type as if speaking):", 
                                         placeholder="I'm feeling...", key="voice_sim")
                if voice_text:
                    # Use text analyzer to simulate voice analysis
                    voice_results = self.voice_analyzer.analyze_audio(b"mock")
                    modal_results['voice'] = voice_results
            except Exception as e:
                st.warning(f"Voice simulation unavailable: {str(e)}")
                
        # Text analysis - lightweight
        if 'text' in st.session_state.selected_modalities:
            text_input = st.text_area(
                "💭 Text Input", 
                placeholder="Share your thoughts, feelings, or concerns...",
                height=100,
                key="text_input"
            )
            if text_input.strip() and text_input != self.last_text:
                text_results = self.text_analyzer.analyze_text(text_input)
                modal_results['text'] = text_results
                self.last_text = text_input
                
        return modal_results
        
    def run_analysis_pipeline(self, modal_results: Dict) -> Dict:
        """Run the complete analysis pipeline with mock data"""
        if not modal_results:
            return {}
            
        # Use mock fusion and classification
        fused_features = self.fusion_module.fuse_modalities(modal_results)
        mental_states = self.mental_health_classifier.classify_states(fused_features)
        risk_scores = self.mental_health_classifier.assess_risk(mental_states)
        
        # Update session data
        timestamp = datetime.now()
        session_entry = {
            'timestamp': timestamp,
            'mental_states': mental_states,
            'risk_scores': risk_scores,
            'modalities': list(modal_results.keys())
        }
        
        st.session_state.session_data.append(session_entry)
        
        # Fix datetime warning by converting to numpy array explicitly
        risk_entry = {
            'timestamp': timestamp,
            'overall_risk': risk_scores.get('overall_risk', 0.0)
        }
        st.session_state.risk_history.append(risk_entry)
        
        st.session_state.current_states = mental_states
        
        # Check for alerts
        self.check_risk_alerts(risk_scores, mental_states)
        
        return {
            'mental_states': mental_states,
            'risk_scores': risk_scores,
            'timestamp': timestamp
        }
        
    def check_risk_alerts(self, risk_scores: Dict, mental_states: Dict):
        """Check for high-risk states and generate alerts"""
        overall_risk = risk_scores.get('overall_risk', 0.0)
        high_threshold = st.session_state.get('high_risk_threshold', 0.8)
        medium_threshold = st.session_state.get('medium_risk_threshold', 0.5)
        
        if overall_risk > high_threshold:
            alert = {
                'timestamp': datetime.now(),
                'level': 'HIGH',
                'overall_risk': overall_risk,
                'message': f"High risk detected: Overall risk {overall_risk:.1%}"
            }
            st.session_state.alerts.append(alert)
        elif overall_risk > medium_threshold:
            alert = {
                'timestamp': datetime.now(),
                'level': 'MEDIUM',
                'overall_risk': overall_risk,
                'message': f"Medium risk detected: Overall risk {overall_risk:.1%}"
            }
            st.session_state.alerts.append(alert)
            
    def render_main_dashboard(self):
        """Render the main monitoring dashboard"""
        if not st.session_state.monitoring_active:
            st.info("👆 Click 'Start Monitoring' to begin analysis")
            
            # Show demo data preview
            if st.session_state.session_data:
                st.subheader("📊 Previous Session Data")
                self.display_session_analytics()
            return
            
        # Show performance indicator
        if st.session_state.performance_mode:
            st.success("⚡ Performance Mode: Optimized for speed")
    
        # Quick processing without heavy spinner
        modal_results = self.process_multimodal_input()
        
        if modal_results:
            analysis_results = self.run_analysis_pipeline(modal_results)
            self.display_real_time_results(analysis_results)
        else:
            st.info("💡 Provide input through selected modalities (camera, voice, or text)")
        
        # Update analytics less frequently
        current_time = time.time()
        if current_time - self.last_analytics_update > 3:  # Only every 3 seconds
            self.display_session_analytics()
            self.last_analytics_update = current_time
            
    def display_real_time_results(self, results: Dict):
        """Display real-time analysis results"""
        if not results:
            return
            
        mental_states = results['mental_states']
        risk_scores = results['risk_scores']
        
        # Three column layout
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col1:
            overall_risk = risk_scores.get('overall_risk', 0.0)
            risk_color = "🔴" if overall_risk > 0.8 else "🟡" if overall_risk > 0.5 else "🟢"
            st.metric(
                "Overall Risk",
                f"{overall_risk:.1%}",
                help="Combined risk assessment"
            )
            st.write(f"**Status: {risk_color}**")
            
            # Quick stats
            st.subheader("📈 Quick Stats")
            if mental_states:
                top_state = max(mental_states.items(), key=lambda x: x[1])
                st.write(f"**Dominant State:** {top_state[0].title()}")
                st.write(f"**Confidence:** {top_state[1]:.1%}")
            
        with col2:
            # Mental states visualization
            st.subheader("🧠 Mental States")
            if mental_states:
                states_df = pd.DataFrame(
                    [(state, score) for state, score in mental_states.items()],
                    columns=['State', 'Confidence']
                )
                states_df = states_df.sort_values('Confidence', ascending=False)
                
                fig = px.bar(
                    states_df, x='Confidence', y='State', orientation='h',
                    color='Confidence',
                    color_continuous_scale='RdYlGn_r'
                )
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No mental state data available")
            
        with col3:
            # Alerts panel
            st.subheader("🚨 Alerts")
            if st.session_state.alerts:
                for alert in list(st.session_state.alerts)[-3:]:
                    alert_color = "🔴" if alert['level'] == 'HIGH' else "🟡"
                    with st.container():
                        st.warning(f"{alert_color} {alert['message']}")
            else:
                st.success("✅ No active alerts")
                
            # Active modalities
            st.subheader("📡 Active Inputs")
            for modality in st.session_state.selected_modalities:
                status = "🟢" if modality in st.session_state.current_states else "⚪"
                st.write(f"{status} {modality.title()}")
                
    def display_session_analytics(self):
        """Display session analytics and trends"""
        if not st.session_state.session_data:
            st.info("No session data available. Start monitoring or add demo data.")
            return
            
        st.header("📊 Session Analytics")
        
        # Simple tabs for different views
        tab1, tab2 = st.tabs(["Risk Timeline", "State Overview"])
        
        with tab1:
            self.render_risk_timeline()
            
        with tab2:
            self.render_state_overview()
            
    def render_risk_timeline(self):
        """Render risk timeline chart with fixed datetime warnings"""
        if len(st.session_state.risk_history) < 2:
            st.info("Collecting more data for timeline...")
            return
            
        risk_data = list(st.session_state.risk_history)
        risk_df = pd.DataFrame(risk_data)
        
        # Fix datetime warning by explicitly converting to numpy array
        if not risk_df.empty and 'timestamp' in risk_df.columns:
            # Convert timestamps to avoid the warning
            risk_df['timestamp'] = pd.to_datetime(risk_df['timestamp'])
            
            fig = px.line(
                risk_df, x='timestamp', y='overall_risk',
                title="Risk Level Over Time",
                labels={'overall_risk': 'Risk Score', 'timestamp': 'Time'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
    def render_state_overview(self):
        """Render state overview"""
        if not st.session_state.session_data:
            return
            
        # Get the most recent states
        recent_data = list(st.session_state.session_data)[-10:]
        
        if recent_data:
            # Calculate average states
            all_states = {}
            for data in recent_data:
                for state, score in data['mental_states'].items():
                    if state not in all_states:
                        all_states[state] = []
                    all_states[state].append(score)
            
            avg_states = {state: np.mean(scores) for state, scores in all_states.items()}
            
            # Display as metrics
            cols = st.columns(4)
            
            top_states = sorted(avg_states.items(), key=lambda x: x[1], reverse=True)[:4]
            
            for i, (state, score) in enumerate(top_states):
                with cols[i]:
                    st.metric(
                        state.title(),
                        f"{score:.1%}"
                    )
                    
    def run(self):
        """Main application entry point"""
        self.render_header()
        self.render_sidebar()
        self.render_main_dashboard()

# Application entry point
if __name__ == "__main__":
    # Set environment variables for better performance
    os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'
    
    app = NeuroCareApp()
    app.run()