import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import time

class DashboardVisualizer:
    def __init__(self):
        """Initialize dashboard visualization components"""
        
        # Color schemes for different elements
        self.risk_colors = {
            'critical': '#FF4444',
            'high': '#FF8800', 
            'medium': '#FFAA00',
            'low': '#00C851'
        }
        
        self.mental_state_colors = {
            'suicidal_ideation': '#FF0000',
            'self_harm': '#CC0000',
            'panic_attack': '#FF6600',
            'extreme_anger': '#FF3300',
            'anxiety': '#FFAA00',
            'aggression': '#FF5500',
            'hopelessness': '#880000',
            'dissociation': '#6699FF',
            'emotional_numbness': '#999999',
            'depressive_episode': '#660066',
            'severe_depression': '#440044',
            'acute_stress': '#FF9900',
            'psychotic_episode': '#990099',
            'manic_episode': '#FF00FF',
            'paranoia': '#AA6600'
        }
        
        self.emotion_colors = {
            'happiness': '#00FF00',
            'sadness': '#0066CC', 
            'anger': '#FF3300',
            'fear': '#9933CC',
            'surprise': '#FFFF00',
            'disgust': '#996600',
            'neutral': '#808080',
            'joy': '#00CC00',
            'love': '#FF69B4'
        }
        
    def render_timeline_chart(self, session_data: List[Dict]):
        """Render interactive timeline chart of mental states over time"""
        if not session_data:
            st.info("No session data available for timeline visualization")
            return
            
        try:
            # Prepare data for timeline
            timeline_data = []
            for entry in session_data:
                timestamp = entry.get('timestamp', datetime.now())
                mental_states = entry.get('mental_states', {})
                risk_scores = entry.get('risk_scores', {})
                
                # Get top mental states for this timestamp
                sorted_states = sorted(mental_states.items(), key=lambda x: x[1], reverse=True)[:5]
                
                for state, confidence in sorted_states:
                    timeline_data.append({
                        'timestamp': timestamp,
                        'state': state,
                        'confidence': confidence,
                        'overall_risk': risk_scores.get('overall_risk', 0.0)
                    })
                    
            if not timeline_data:
                st.warning("No valid timeline data to display")
                return
                
            df = pd.DataFrame(timeline_data)
            
            # Create timeline chart
            fig = px.scatter(
                df, 
                x='timestamp', 
                y='state',
                size='confidence',
                color='overall_risk',
                color_continuous_scale='Reds',
                title="Mental Health States Timeline",
                labels={
                    'timestamp': 'Time',
                    'state': 'Mental Health State',
                    'confidence': 'Confidence',
                    'overall_risk': 'Risk Level'
                },
                hover_data=['confidence', 'overall_risk']
            )
            
            fig.update_layout(
                height=500,
                showlegend=True,
                xaxis_title="Time",
                yaxis_title="Mental Health States"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Additional timeline metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                avg_risk = df['overall_risk'].mean()
                st.metric("Average Risk", f"{avg_risk:.1%}")
                
            with col2:
                max_risk = df['overall_risk'].max()
                st.metric("Peak Risk", f"{max_risk:.1%}")
                
            with col3:
                unique_states = df['state'].nunique()
                st.metric("States Detected", unique_states)
                
        except Exception as e:
            st.error(f"Error rendering timeline chart: {e}")
            
    def render_state_heatmap(self, session_data: List[Dict]):
        """Render heatmap of mental health states"""
        if not session_data:
            st.info("No session data available for heatmap")
            return
            
        try:
            # Prepare heatmap data
            heatmap_data = {}
            timestamps = []
            
            for entry in session_data:
                timestamp = entry.get('timestamp', datetime.now())
                mental_states = entry.get('mental_states', {})
                timestamps.append(timestamp)
                
                for state, confidence in mental_states.items():
                    if state not in heatmap_data:
                        heatmap_data[state] = []
                    heatmap_data[state].append(confidence)
                    
            if not heatmap_data:
                st.warning("No mental state data for heatmap")
                return
                
            # Create DataFrame for heatmap
            max_length = max(len(values) for values in heatmap_data.values())
            
            # Pad shorter lists with zeros
            for state in heatmap_data:
                while len(heatmap_data[state]) < max_length:
                    heatmap_data[state].append(0.0)
                    
            heatmap_df = pd.DataFrame(heatmap_data)
            
            # Create heatmap
            fig = go.Figure(data=go.Heatmap(
                z=heatmap_df.T.values,
                x=list(range(len(heatmap_df))),
                y=heatmap_df.columns,
                colorscale='RdYlBu_r',
                colorbar=dict(title="Confidence Score")
            ))
            
            fig.update_layout(
                title="Mental Health States Intensity Heatmap",
                xaxis_title="Time Points",
                yaxis_title="Mental Health States",
                height=600
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error rendering heatmap: {e}")
            
    def render_risk_trends(self, risk_history: List[Dict]):
        """Render risk level trends over time"""
        if not risk_history:
            st.info("No risk history data available")
            return
            
        try:
            # Prepare risk trend data
            df_risk = pd.DataFrame(risk_history)
            
            if df_risk.empty:
                st.warning("Risk history data is empty")
                return
                
            # Create risk trend chart
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=df_risk['timestamp'],
                y=df_risk['overall_risk'],
                mode='lines+markers',
                name='Overall Risk',
                line=dict(color='red', width=2),
                marker=dict(size=6)
            ))
            
            # Add risk level zones
            fig.add_hline(y=0.8, line_dash="dash", line_color="red", 
                         annotation_text="Critical Risk")
            fig.add_hline(y=0.5, line_dash="dash", line_color="orange", 
                         annotation_text="High Risk")
            fig.add_hline(y=0.3, line_dash="dash", line_color="yellow", 
                         annotation_text="Medium Risk")
            
            fig.update_layout(
                title="Risk Level Trends Over Time",
                xaxis_title="Time",
                yaxis_title="Risk Level",
                yaxis=dict(range=[0, 1]),
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk statistics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                current_risk = df_risk['overall_risk'].iloc[-1] if len(df_risk) > 0 else 0
                st.metric("Current Risk", f"{current_risk:.1%}")
                
            with col2:
                avg_risk = df_risk['overall_risk'].mean()
                st.metric("Average Risk", f"{avg_risk:.1%}")
                
            with col3:
                max_risk = df_risk['overall_risk'].max()
                st.metric("Peak Risk", f"{max_risk:.1%}")
                
            with col4:
                # Calculate trend
                if len(df_risk) >= 2:
                    recent_trend = df_risk['overall_risk'].iloc[-1] - df_risk['overall_risk'].iloc[-2]
                    trend_direction = "↗️" if recent_trend > 0.05 else "↘️" if recent_trend < -0.05 else "➡️"
                    st.metric("Trend", f"{trend_direction}")
                else:
                    st.metric("Trend", "➡️")
                    
        except Exception as e:
            st.error(f"Error rendering risk trends: {e}")
            
    def render_insights(self, session_data: List[Dict]):
        """Render AI-generated insights and recommendations"""
        if not session_data:
            st.info("No data available for insights generation")
            return
            
        try:
            insights = self.generate_insights(session_data)
            
            st.subheader("🔍 AI-Generated Insights")
            
            # Risk Assessment Insights
            if insights.get('risk_insights'):
                st.markdown("### ⚠️ Risk Assessment")
                for insight in insights['risk_insights']:
                    if insight['level'] == 'critical':
                        st.error(f"🚨 {insight['message']}")
                    elif insight['level'] == 'warning':
                        st.warning(f"⚠️ {insight['message']}")
                    else:
                        st.info(f"ℹ️ {insight['message']}")
                        
            # Pattern Insights
            if insights.get('pattern_insights'):
                st.markdown("### 📊 Pattern Analysis")
                for insight in insights['pattern_insights']:
                    st.write(f"• {insight}")
                    
            # Recommendations
            if insights.get('recommendations'):
                st.markdown("### 💡 Recommendations")
                for rec in insights['recommendations']:
                    if rec['priority'] == 'high':
                        st.error(f"🔴 **High Priority:** {rec['action']}")
                    elif rec['priority'] == 'medium':
                        st.warning(f"🟡 **Medium Priority:** {rec['action']}")
                    else:
                        st.info(f"🔵 **Low Priority:** {rec['action']}")
                        
            # Trends
            if insights.get('trend_analysis'):
                st.markdown("### 📈 Trend Analysis")
                trends = insights['trend_analysis']
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Improving Areas:**")
                    for trend in trends.get('improving', []):
                        st.success(f"✅ {trend}")
                        
                with col2:
                    st.write("**Areas of Concern:**")
                    for trend in trends.get('concerning', []):
                        st.error(f"❌ {trend}")
                        
        except Exception as e:
            st.error(f"Error generating insights: {e}")
            
    def generate_insights(self, session_data: List[Dict]) -> Dict:
        """Generate AI insights from session data"""
        try:
            insights = {
                'risk_insights': [],
                'pattern_insights': [],
                'recommendations': [],
                'trend_analysis': {'improving': [], 'concerning': []}
            }
            
            if len(session_data) < 3:
                insights['risk_insights'].append({
                    'level': 'info',
                    'message': 'Insufficient data for comprehensive analysis. Continue monitoring for better insights.'
                })
                return insights
                
            # Analyze recent risk levels
            recent_risks = [entry.get('risk_scores', {}).get('overall_risk', 0.0) 
                           for entry in session_data[-10:]]
            
            current_risk = recent_risks[-1] if recent_risks else 0.0
            avg_risk = np.mean(recent_risks) if recent_risks else 0.0
            
            # Risk level insights
            if current_risk > 0.8:
                insights['risk_insights'].append({
                    'level': 'critical',
                    'message': 'Current risk level is critically high. Immediate professional intervention recommended.'
                })
                insights['recommendations'].append({
                    'priority': 'high',
                    'action': 'Contact emergency services or crisis helpline immediately'
                })
            elif current_risk > 0.6:
                insights['risk_insights'].append({
                    'level': 'warning',
                    'message': 'Elevated risk level detected. Professional consultation recommended.'
                })
                insights['recommendations'].append({
                    'priority': 'high',
                    'action': 'Schedule appointment with mental health professional'
                })
            elif current_risk > 0.4:
                insights['risk_insights'].append({
                    'level': 'warning',
                    'message': 'Moderate risk level. Close monitoring recommended.'
                })
                insights['recommendations'].append({
                    'priority': 'medium',
                    'action': 'Consider speaking with a counselor or therapist'
                })
                
            # Pattern analysis
            mental_states_freq = {}
            for entry in session_data:
                states = entry.get('mental_states', {})
                for state, confidence in states.items():
                    if confidence > 0.5:  # Significant confidence
                        mental_states_freq[state] = mental_states_freq.get(state, 0) + 1
                        
            if mental_states_freq:
                most_frequent = max(mental_states_freq.items(), key=lambda x: x[1])
                insights['pattern_insights'].append(
                    f"Most frequently detected state: {most_frequent[0]} ({most_frequent[1]} occurrences)"
                )
                
            # Trend analysis
            if len(recent_risks) >= 5:
                early_avg = np.mean(recent_risks[:len(recent_risks)//2])
                late_avg = np.mean(recent_risks[len(recent_risks)//2:])
                
                if late_avg > early_avg + 0.1:
                    insights['trend_analysis']['concerning'].append(
                        "Overall risk levels are increasing over time"
                    )
                    insights['recommendations'].append({
                        'priority': 'medium',
                        'action': 'Increase monitoring frequency and consider professional support'
                    })
                elif early_avg > late_avg + 0.1:
                    insights['trend_analysis']['improving'].append(
                        "Overall risk levels are decreasing over time"
                    )
                    insights['recommendations'].append({
                        'priority': 'low',
                        'action': 'Continue current coping strategies and maintain regular monitoring'
                    })
                    
            # Modality-specific insights
            modalities_used = set()
            for entry in session_data:
                modalities_used.update(entry.get('modalities', []))
                
            if len(modalities_used) < 2:
                insights['recommendations'].append({
                    'priority': 'low',
                    'action': f'Consider using additional input modalities for more comprehensive analysis'
                })
                
            # Time-based patterns
            timestamps = [entry.get('timestamp', datetime.now()) for entry in session_data]
            if timestamps:
                hours = [ts.hour for ts in timestamps if hasattr(ts, 'hour')]
                if hours:
                    peak_hour = max(set(hours), key=hours.count)
                    insights['pattern_insights'].append(
                        f"Most active monitoring time: {peak_hour}:00"
                    )
                    
            return insights
            
        except Exception as e:
            return {
                'risk_insights': [{'level': 'error', 'message': f'Error generating insights: {e}'}],
                'pattern_insights': [],
                'recommendations': [],
                'trend_analysis': {'improving': [], 'concerning': []}
            }
            
    def render_real_time_dashboard(self, current_state: Dict):
        """Render real-time dashboard with current mental state"""
        if not current_state:
            st.info("No current state data available")
            return
            
        try:
            # Main risk gauge
            col1, col2, col3 = st.columns([2, 1, 2])
            
            with col1:
                self.render_risk_gauge(current_state)
                
            with col2:
                self.render_alert_status(current_state)
                
            with col3:
                self.render_top_states(current_state)
                
            # Detailed state breakdown
            st.markdown("---")
            self.render_state_breakdown(current_state)
            
        except Exception as e:
            st.error(f"Error rendering real-time dashboard: {e}")
            
    def render_risk_gauge(self, current_state: Dict):
        """Render circular risk gauge"""
        try:
            overall_risk = current_state.get('overall_risk', 0.0)
            
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = overall_risk * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Overall Risk Level"},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "red"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgray"},
                        {'range': [30, 50], 'color': "yellow"},
                        {'range': [50, 80], 'color': "orange"},
                        {'range': [80, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error rendering risk gauge: {e}")
            
    def render_alert_status(self, current_state: Dict):
        """Render current alert status"""
        try:
            overall_risk = current_state.get('overall_risk', 0.0)
            
            if overall_risk > 0.8:
                st.markdown("""
                <div style='padding: 20px; background-color: #FF4444; color: white; 
                           border-radius: 10px; text-align: center;'>
                    <h3>🚨 CRITICAL</h3>
                    <p>Immediate intervention needed</p>
                </div>
                """, unsafe_allow_html=True)
            elif overall_risk > 0.6:
                st.markdown("""
                <div style='padding: 20px; background-color: #FF8800; color: white; 
                           border-radius: 10px; text-align: center;'>
                    <h3>⚠️ HIGH RISK</h3>
                    <p>Professional help recommended</p>
                </div>
                """, unsafe_allow_html=True)
            elif overall_risk > 0.3:
                st.markdown("""
                <div style='padding: 20px; background-color: #FFAA00; color: white; 
                           border-radius: 10px; text-align: center;'>
                    <h3>🟡 MODERATE</h3>
                    <p>Continue monitoring</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style='padding: 20px; background-color: #00C851; color: white; 
                           border-radius: 10px; text-align: center;'>
                    <h3>✅ LOW RISK</h3>
                    <p>Normal range</p>
                </div>
                """, unsafe_allow_html=True)
                
        except Exception as e:
            st.error(f"Error rendering alert status: {e}")
            
    def render_top_states(self, current_state: Dict):
        """Render top detected mental health states"""
        try:
            mental_states = current_state.get('mental_states', {})
            
            if not mental_states:
                st.info("No mental states detected")
                return
                
            # Get top 5 states
            sorted_states = sorted(mental_states.items(), key=lambda x: x[1], reverse=True)[:5]
            
            st.markdown("**Top Mental States:**")
            for state, confidence in sorted_states:
                if confidence > 0.1:  # Only show significant states
                    confidence_pct = confidence * 100
                    color = self.mental_state_colors.get(state, '#808080')
                    
                    st.markdown(f"""
                    <div style='margin: 5px 0; padding: 5px; border-left: 4px solid {color}; 
                               background-color: #f9f9f9;'>
                        <strong>{state.replace('_', ' ').title()}</strong><br>
                        <small>{confidence_pct:.1f}% confidence</small>
                    </div>
                    """, unsafe_allow_html=True)
                    
        except Exception as e:
            st.error(f"Error rendering top states: {e}")
            
    def render_state_breakdown(self, current_state: Dict):
        """Render detailed breakdown of all mental states"""
        try:
            mental_states = current_state.get('mental_states', {})
            
            if not mental_states:
                return
                
            # Create horizontal bar chart
            states_df = pd.DataFrame([
                {'State': state.replace('_', ' ').title(), 'Confidence': confidence}
                for state, confidence in mental_states.items()
                if confidence > 0.05  # Filter out very low confidence states
            ]).sort_values('Confidence', ascending=True)
            
            if states_df.empty:
                return
                
            fig = px.bar(
                states_df, 
                y='State', 
                x='Confidence',
                orientation='h',
                title="Detailed Mental State Analysis",
                color='Confidence',
                color_continuous_scale='RdYlGn_r'
            )
            
            fig.update_layout(height=max(300, len(states_df) * 25))
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error rendering state breakdown: {e}")
            
    def render_modality_comparison(self, modal_results: Dict):
        """Render comparison between different modalities"""
        if not modal_results or len(modal_results) < 2:
            return
            
        try:
            st.subheader("🔄 Modality Comparison")
            
            # Compare emotions across modalities
            emotion_comparison = {}
            for modality, results in modal_results.items():
                emotions = results.get('emotions', {})
                for emotion, score in emotions.items():
                    if emotion not in emotion_comparison:
                        emotion_comparison[emotion] = {}
                    emotion_comparison[emotion][modality] = score
                    
            if emotion_comparison:
                # Create comparison DataFrame
                comparison_df = pd.DataFrame(emotion_comparison).T.fillna(0)
                
                # Create grouped bar chart
                fig = px.bar(
                    comparison_df.reset_index(), 
                    x='index',
                    y=comparison_df.columns.tolist(),
                    title="Emotion Detection Across Modalities",
                    barmode='group'
                )
                
                fig.update_layout(
                    xaxis_title="Emotions",
                    yaxis_title="Confidence Score",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
            # Show modality reliability
            col1, col2, col3 = st.columns(3)
            
            for i, (modality, results) in enumerate(modal_results.items()):
                confidence = results.get('confidence', 0.0)
                with [col1, col2, col3][i % 3]:
                    st.metric(
                        f"{modality.title()} Reliability",
                        f"{confidence:.1%}"
                    )
                    
        except Exception as e:
            st.error(f"Error rendering modality comparison: {e}")
