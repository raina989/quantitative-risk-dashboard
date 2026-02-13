# frontend/realtime_dashboard.py
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import random
from typing import Dict, List, Optional
import sys
import os
import asyncio
import threading
from queue import Queue

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.app.services.alert_manager import AlertManager, AlertSeverity, AlertType

class RealtimeRiskDashboard:
    """
    Real-time quantitative risk dashboard with live updates.
    """
    
    def __init__(self):
        """Initialize the real-time dashboard."""
        self.setup_page_config()
        self.initialize_session_state()
        self.load_custom_css()
        
        # Initialize alert manager
        self.alert_manager = AlertManager()
        
        # Alert queue for real-time updates
        self.alert_queue = Queue()
        self.alert_manager.subscribe_websocket(self.alert_queue.put)
    
    def setup_page_config(self):
        """Configure Streamlit page settings."""
        st.set_page_config(
            page_title="Quantitative Risk Dashboard - Real-Time",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def initialize_session_state(self):
        """Initialize session state variables."""
        if 'last_update' not in st.session_state:
            st.session_state.last_update = datetime.now()
        
        if 'auto_refresh' not in st.session_state:
            st.session_state.auto_refresh = True
        
        if 'refresh_interval' not in st.session_state:
            st.session_state.refresh_interval = 10  # seconds
        
        if 'selected_portfolio' not in st.session_state:
            st.session_state.selected_portfolio = "Global Macro Fund"
        
        if 'alerts' not in st.session_state:
            st.session_state.alerts = []
        
        if 'portfolio_value' not in st.session_state:
            st.session_state.portfolio_value = 100_000_000
        
        if 'var_history' not in st.session_state:
            # Generate sample VaR history
            dates = pd.date_range(end=datetime.now(), periods=100, freq='D')
            var_values = np.random.normal(1_500_000, 200_000, 100) + np.sin(np.arange(100)) * 100_000
            var_values = np.abs(var_values)
            
            st.session_state.var_history = pd.DataFrame({
                'date': dates,
                'var_95': var_values,
                'var_99': var_values * 1.3,
                'limit': [2_000_000] * 100
            }).set_index('date')
    
    def load_custom_css(self):
        """Load custom CSS for dashboard styling."""
        st.markdown("""
        <style>
            /* Main dashboard styling */
            .main-header {
                font-size: 2.2rem;
                font-weight: 700;
                color: #0A2472;
                margin-bottom: 0.5rem;
            }
            
            .sub-header {
                font-size: 1.3rem;
                font-weight: 600;
                color: #2E3B4E;
                margin-top: 1rem;
                margin-bottom: 0.5rem;
            }
            
            /* Metric cards */
            .metric-card {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 1.2rem;
                border-radius: 10px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                margin: 0.5rem 0;
            }
            
            .metric-label {
                font-size: 0.9rem;
                opacity: 0.9;
                margin-bottom: 0.3rem;
            }
            
            .metric-value {
                font-size: 1.8rem;
                font-weight: 700;
            }
            
            .metric-delta {
                font-size: 0.9rem;
                margin-top: 0.3rem;
            }
            
            /* Alert styling */
            .critical-alert {
                background-color: #FEE2E2;
                border-left: 5px solid #DC2626;
                padding: 1rem;
                border-radius: 5px;
                margin: 0.5rem 0;
                animation: pulse 2s infinite;
            }
            
            .high-alert {
                background-color: #FFEDD5;
                border-left: 5px solid #F97316;
                padding: 1rem;
                border-radius: 5px;
                margin: 0.5rem 0;
            }
            
            .medium-alert {
                background-color: #FEF9C3;
                border-left: 5px solid #EAB308;
                padding: 1rem;
                border-radius: 5px;
                margin: 0.5rem 0;
            }
            
            .info-alert {
                background-color: #DBEAFE;
                border-left: 5px solid #3B82F6;
                padding: 1rem;
                border-radius: 5px;
                margin: 0.5rem 0;
            }
            
            @keyframes pulse {
                0% { opacity: 1; }
                50% { opacity: 0.8; }
                100% { opacity: 1; }
            }
            
            /* Status indicators */
            .status-green {
                color: #10B981;
                font-weight: 600;
            }
            
            .status-yellow {
                color: #F59E0B;
                font-weight: 600;
            }
            
            .status-red {
                color: #EF4444;
                font-weight: 600;
            }
            
            /* Custom progress bar */
            .progress-bar-container {
                background-color: #E5E7EB;
                border-radius: 10px;
                height: 10px;
                margin: 0.5rem 0;
            }
            
            .progress-bar-fill {
                background: linear-gradient(90deg, #3B82F6 0%, #2563EB 100%);
                border-radius: 10px;
                height: 10px;
                transition: width 0.5s;
            }
            
            /* Risk gauge */
            .gauge-container {
                padding: 1rem;
                background-color: white;
                border-radius: 10px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }
            
            /* Real-time indicator */
            .live-indicator {
                display: inline-block;
                width: 10px;
                height: 10px;
                background-color: #10B981;
                border-radius: 50%;
                animation: pulse 1.5s infinite;
                margin-right: 5px;
            }
        </style>
        """, unsafe_allow_html=True)
    
    def render_header(self):
        """Render dashboard header with real-time status."""
        col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
        
        with col1:
            st.markdown('<h1 class="main-header">📊 Quantitative Risk Dashboard</h1>', unsafe_allow_html=True)
            st.markdown(f'<span class="live-indicator"></span> **Live Updates** | Last Update: {st.session_state.last_update.strftime("%H:%M:%S")}', unsafe_allow_html=True)
        
        with col2:
            st.markdown("### Portfolio")
            selected = st.selectbox(
                "",
                ["Global Macro Fund", "Equity Long/Short", "Volatility Arbitrage", "Fixed Income"],
                label_visibility="collapsed"
            )
            st.session_state.selected_portfolio = selected
        
        with col3:
            st.markdown("### Refresh")
            auto_refresh = st.checkbox("Auto-refresh", value=st.session_state.auto_refresh)
            st.session_state.auto_refresh = auto_refresh
            
            if auto_refresh:
                interval = st.selectbox("", ["5s", "10s", "30s", "60s"], index=1, label_visibility="collapsed")
                st.session_state.refresh_interval = int(interval.replace('s', ''))
        
        with col4:
            st.markdown("### Actions")
            if st.button("🔄 Refresh Now", use_container_width=True):
                st.session_state.last_update = datetime.now()
                st.rerun()
    
    def render_sidebar(self):
        """Render sidebar with controls and filters."""
        with st.sidebar:
            st.markdown("## 🔍 Risk Filters")
            
            # VaR Settings
            st.markdown("### VaR Parameters")
            confidence = st.slider(
                "Confidence Level",
                min_value=90, max_value=99, value=95, step=1,
                help="Confidence level for VaR calculation"
            )
            
            var_method = st.selectbox(
                "VaR Methodology",
                ["Historical", "Parametric", "Monte Carlo"],
                help="Method used to calculate VaR"
            )
            
            horizon = st.selectbox(
                "Horizon",
                ["1 Day", "10 Day", "1 Month"],
                help="Risk horizon"
            )
            
            # Stress Testing
            st.markdown("### Stress Scenarios")
            selected_scenarios = st.multiselect(
                "Active Scenarios",
                ["2008 Crisis", "COVID Crash", "Rate Shock", "Vol Spike", "Liquidity Dry-up"],
                default=["2008 Crisis", "COVID Crash"]
            )
            
            # Alert Settings
            st.markdown("### Alert Configuration")
            show_critical = st.checkbox("Show Critical", value=True)
            show_high = st.checkbox("Show High", value=True)
            show_medium = st.checkbox("Show Medium", value=True)
            show_low = st.checkbox("Show Low", value=False)
            
            # Portfolio Filters
            st.markdown("### Portfolio View")
            view_level = st.radio(
                "View Level",
                ["Executive", "Risk Manager", "Trader", "Analyst"],
                help="Role-based dashboard view"
            )
            
            st.session_state.view_level = view_level
            
            # Export
            st.markdown("### Export")
            if st.button("📥 Export Report", use_container_width=True):
                st.success("Report generation started...")
            
            st.markdown("---")
            st.markdown("**Confidential - Zetheta Algorithms**")
            st.markdown("*Real-Time Risk Monitoring System*")
            
            return {
                'confidence': confidence / 100,
                'var_method': var_method.lower(),
                'horizon': horizon,
                'scenarios': selected_scenarios,
                'alert_filters': {
                    'critical': show_critical,
                    'high': show_high,
                    'medium': show_medium,
                    'low': show_low
                },
                'view_level': view_level
            }
    
    def render_key_metrics(self):
        """Render key risk metrics with real-time updates."""
        st.markdown('<h2 class="sub-header">📈 Key Risk Metrics</h2>', unsafe_allow_html=True)
        
        # Simulate real-time data changes
        if st.session_state.auto_refresh:
            # Random walk for demo purposes
            change_factor = np.random.normal(0, 0.02)
            st.session_state.portfolio_value *= (1 + change_factor * 0.01)
        
        # Calculate VaR
        var_95 = st.session_state.portfolio_value * 0.015 * (0.95 + np.random.normal(0, 0.02))
        var_limit = st.session_state.portfolio_value * 0.02
        var_utilization = var_95 / var_limit
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="metric-label">Portfolio Value</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">${st.session_state.portfolio_value:,.0f}</div>', unsafe_allow_html=True)
            
            # Daily P&L
            daily_pnl = st.session_state.portfolio_value * np.random.normal(0.0005, 0.01)
            pnl_color = "status-green" if daily_pnl > 0 else "status-red"
            st.markdown(f'<div class="metric-delta">Daily P&L: <span class="{pnl_color}">${daily_pnl:+,.0f}</span></div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="metric-label">VaR (95%, 1d)</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">${var_95:,.0f}</div>', unsafe_allow_html=True)
            
            # Utilization gauge
            gauge_color = "status-green" if var_utilization < 0.8 else "status-yellow" if var_utilization < 1.0 else "status-red"
            st.markdown(f'<div class="metric-delta">Utilization: <span class="{gauge_color}">{var_utilization:.1%}</span> of ${var_limit:,.0f}</div>', unsafe_allow_html=True)
            
            # Progress bar
            st.markdown(f'''
            <div class="progress-bar-container">
                <div class="progress-bar-fill" style="width: {var_utilization * 100}%;"></div>
            </div>
            ''', unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="metric-label">Expected Shortfall</div>', unsafe_allow_html=True)
            cvar = var_95 * 1.4
            st.markdown(f'<div class="metric-value">${cvar:,.0f}</div>', unsafe_allow_html=True)
            st.markdown('<div class="metric-delta">CVaR (97.5%)</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="metric-label">Stress Loss</div>', unsafe_allow_html=True)
            stress_loss = st.session_state.portfolio_value * np.random.uniform(0.05, 0.15)
            st.markdown(f'<div class="metric-value">-${stress_loss:,.0f}</div>', unsafe_allow_html=True)
            st.markdown('<div class="metric-delta">Worst Scenario: COVID Crash</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    def render_var_chart(self):
        """Render real-time VaR history chart."""
        st.markdown('<h2 class="sub-header">📉 Value at Risk History</h2>', unsafe_allow_html=True)
        
        # Simulate new data point
        if st.session_state.auto_refresh:
            new_date = datetime.now()
            new_var = st.session_state.var_history['var_95'].iloc[-1] * (1 + np.random.normal(0, 0.03))
            new_var = np.clip(new_var, 800_000, 2_500_000)
            
            new_row = pd.DataFrame({
                'date': [new_date],
                'var_95': [new_var],
                'var_99': [new_var * 1.3],
                'limit': [2_000_000]
            }).set_index('date')
            
            st.session_state.var_history = pd.concat([st.session_state.var_history, new_row])
            st.session_state.var_history = st.session_state.var_history.iloc[-100:]  # Keep last 100
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=st.session_state.var_history.index,
            y=st.session_state.var_history['var_95'],
            name='VaR (95%)',
            line=dict(color='#3B82F6', width=2),
            hovertemplate='Date: %{x|%Y-%m-%d}<br>VaR: $%{y:,.0f}<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=st.session_state.var_history.index,
            y=st.session_state.var_history['var_99'],
            name='VaR (99%)',
            line=dict(color='#8B5CF6', width=2, dash='dash'),
            hovertemplate='Date: %{x|%Y-%m-%d}<br>VaR: $%{y:,.0f}<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=st.session_state.var_history.index,
            y=st.session_state.var_history['limit'],
            name='Limit',
            line=dict(color='#EF4444', width=2, dash='dot'),
            hovertemplate='Limit: $%{y:,.0f}<extra></extra>'
        ))
        
        fig.update_layout(
            height=400,
            hovermode='x unified',
            yaxis=dict(title='VaR ($)', tickformat='$,.0f'),
            xaxis=dict(title='Date'),
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
            margin=dict(l=50, r=50, t=50, b=50)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_greeks_dashboard(self):
        """Render Greeks exposure dashboard."""
        st.markdown('<h2 class="sub-header">📊 Greeks Exposure</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Greeks by underlying
            underlyings = ['SPX', 'NDX', 'RUT', 'VIX', 'FX', 'Commodities']
            delta_values = [250_000, 150_000, -50_000, 75_000, 120_000, -30_000]
            gamma_values = [15_000, 8_000, -5_000, 3_000, 6_000, -2_000]
            vega_values = [120_000, 80_000, 40_000, 60_000, 30_000, 20_000]
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                name='Delta',
                x=underlyings,
                y=delta_values,
                marker_color='#3B82F6'
            ))
            
            fig.add_trace(go.Bar(
                name='Vega',
                x=underlyings,
                y=vega_values,
                marker_color='#F59E0B'
            ))
            
            fig.update_layout(
                title='Delta & Vega by Underlying',
                barmode='group',
                height=350,
                yaxis=dict(title='Exposure ($)', tickformat='$,.0f')
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Gamma exposure profile
            spot_pct_change = np.linspace(-10, 10, 50)
            gamma_exposure = 500 * spot_pct_change + 1000 * np.sin(spot_pct_change * 0.3)
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=spot_pct_change,
                y=gamma_exposure,
                fill='tozeroy',
                line=dict(color='#8B5CF6', width=3),
                name='Gamma Exposure'
            ))
            
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
            
            fig.update_layout(
                title='Gamma Exposure Profile',
                xaxis=dict(title='Spot Change (%)'),
                yaxis=dict(title='Gamma ($ per 1% move)'),
                height=350,
                hovermode='x'
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    def render_stress_test_results(self, config):
        """Render stress test results."""
        st.markdown('<h2 class="sub-header">🧪 Stress Test Results</h2>', unsafe_allow_html=True)
        
        # Stress test data
        scenarios = ['2008 Crisis', 'COVID Crash', 'Rate +200bps', 'Vol Spike', 'Liquidity Crisis']
        losses = [-15.2, -12.8, -8.5, -10.2, -18.5]
        
        colors = ['#EF4444' if x < -15 else '#F97316' if x < -12 else '#F59E0B' for x in losses]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=scenarios,
            y=losses,
            marker_color=colors,
            text=[f'{x:.1f}%' for x in losses],
            textposition='outside',
            hovertemplate='Scenario: %{x}<br>Loss: %{y:.1f}%<extra></extra>'
        ))
        
        fig.add_hline(y=0, line_width=1, line_color='gray')
        fig.add_hline(y=-10, line_dash="dash", line_color="#F59E0B", annotation_text="Warning Level")
        fig.add_hline(y=-15, line_dash="dash", line_color="#EF4444", annotation_text="Critical Level")
        
        fig.update_layout(
            height=400,
            yaxis=dict(title='P&L Impact (%)', range=[-25, 5]),
            xaxis_tickangle=-45,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed stress table
        with st.expander("📋 Detailed Stress Test Results"):
            stress_df = pd.DataFrame({
                'Scenario': scenarios,
                'P&L Impact (%)': losses,
                'P&L Impact ($)': [f"${st.session_state.portfolio_value * abs(l)/100:,.0f}" for l in losses],
                'VaR (Stress)': [f"${st.session_state.portfolio_value * 0.025 * (1 + i/100):,.0f}" for i in range(5)],
                'Recovery Days': [45, 23, 12, 18, 60],
                'Limit Breach': ['Yes' if l < -15 else 'No' for l in losses]
            })
            
            st.dataframe(stress_df, use_container_width=True)
    
    def render_alert_console(self, config):
        """Render real-time alert console."""
        st.markdown('<h2 class="sub-header">🚨 Real-Time Alert Console</h2>', unsafe_allow_html=True)
        
        # Simulate new alerts for demo
        if st.session_state.auto_refresh and random.random() < 0.3:  # 30% chance per refresh
            alert_types = [
                ("VaR Limit Approaching", AlertSeverity.MEDIUM),
                ("Position Concentration", AlertSeverity.HIGH),
                ("Correlation Breakdown", AlertSeverity.MEDIUM),
                ("Drawdown Warning", AlertSeverity.HIGH),
                ("Capacity Alert", AlertSeverity.CRITICAL)
            ]
            
            alert_msg, severity = random.choice(alert_types)
            
            alert = self.alert_manager._create_alert(
                alert_type=AlertType.VAR_BREACH,
                severity=severity,
                portfolio_id=st.session_state.selected_portfolio,
                strategy_name="Global Strategy",
                message=alert_msg,
                details={'source': 'real-time_monitor', 'value': random.random()}
            )
            
            st.session_state.alerts.insert(0, {
                'id': alert.alert_id,
                'severity': severity.value,
                'message': alert_msg,
                'time': datetime.now(),
                'details': alert.details
            })
            
            # Keep only last 20 alerts
            st.session_state.alerts = st.session_state.alerts[:20]
        
        # Alert filters
        alert_filters = config['alert_filters']
        
        # Stats
        col1, col2, col3, col4 = st.columns(4)
        
        critical_count = sum(1 for a in st.session_state.alerts if a['severity'] == 'critical')
        high_count = sum(1 for a in st.session_state.alerts if a['severity'] == 'high')
        medium_count = sum(1 for a in st.session_state.alerts if a['severity'] == 'medium')
        low_count = sum(1 for a in st.session_state.alerts if a['severity'] == 'low')
        
        with col1:
            st.metric("Critical", critical_count, delta_color="off")
        with col2:
            st.metric("High", high_count)
        with col3:
            st.metric("Medium", medium_count)
        with col4:
            st.metric("Low", low_count)
        
        # Alert list
        for alert in st.session_state.alerts:
            severity = alert['severity']
            
            # Apply filters
            if not alert_filters.get(severity, True):
                continue
            
            if severity == 'critical':
                container = st.container()
                with container:
                    st.markdown(f'''
                    <div class="critical-alert">
                        <strong>🔴 CRITICAL</strong> {alert['message']}<br>
                        <small>ID: {alert['id']} | Time: {alert['time'].strftime("%H:%M:%S")} | Portfolio: {st.session_state.selected_portfolio}</small>
                    </div>
                    ''', unsafe_allow_html=True)
                    
                    col1, col2 = st.columns([1, 10])
                    with col1:
                        if st.button("✓", key=f"ack_{alert['id']}"):
                            st.success("Acknowledged")
            
            elif severity == 'high':
                st.markdown(f'''
                <div class="high-alert">
                    <strong>🟠 HIGH</strong> {alert['message']}<br>
                    <small>Time: {alert['time'].strftime("%H:%M:%S")}</small>
                </div>
                ''', unsafe_allow_html=True)
            
            elif severity == 'medium':
                st.markdown(f'''
                <div class="medium-alert">
                    <strong>🟡 MEDIUM</strong> {alert['message']}<br>
                    <small>Time: {alert['time'].strftime("%H:%M:%S")}</small>
                </div>
                ''', unsafe_allow_html=True)
            
            else:
                st.markdown(f'''
                <div class="info-alert">
                    <strong>🔵 INFO</strong> {alert['message']}<br>
                    <small>Time: {alert['time'].strftime("%H:%M:%S")}</small>
                </div>
                ''', unsafe_allow_html=True)
        
        if not st.session_state.alerts:
            st.info("✅ No active alerts")
    
    def render_position_risk(self):
        """Render position-level risk analysis."""
        st.markdown('<h2 class="sub-header">📋 Position Risk Analysis</h2>', unsafe_allow_html=True)
        
        # Sample position data
        positions = pd.DataFrame({
            'Instrument': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA'],
            'Quantity': [10000, 8000, 5000, 3000, 2000, 6000, 4000],
            'Price': [175.50, 330.25, 140.75, 145.80, 240.50, 320.20, 450.30],
            'Delta': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            'Gamma': [0, 0, 0, 0, 0, 0, 0],
            'Vega': [0, 0, 0, 0, 0, 0, 0],
            'PnL Daily': np.random.normal(5000, 2000, 7),
            'VaR Contribution': np.random.uniform(0.05, 0.20, 7) * 1000000
        })
        
        positions['Position Value'] = positions['Quantity'] * positions['Price']
        positions['Weight'] = positions['Position Value'] / positions['Position Value'].sum()
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Treemap of position concentration
            fig = px.treemap(
                positions,
                path=['Instrument'],
                values='Position Value',
                color='VaR Contribution',
                color_continuous_scale='RdYlGn_r',
                title='Position Concentration & VaR Contribution',
                hover_data={'Position Value': ':,.0f', 'Weight': ':.1%'}
            )
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Concentration Alerts")
            
            # Check for concentration
            for _, pos in positions.iterrows():
                if pos['Weight'] > 0.15:
                    st.markdown(f'''
                    <div class="warning-alert">
                        <strong>⚠️ Concentration Warning</strong><br>
                        {pos['Instrument']}: {pos['Weight']:.1%} of portfolio
                    </div>
                    ''', unsafe_allow_html=True)
                elif pos['Weight'] > 0.10:
                    st.markdown(f'''
                    <div class="info-alert">
                        <strong>ℹ️ Monitor</strong><br>
                        {pos['Instrument']}: {pos['Weight']:.1%} of portfolio
                    </div>
                    ''', unsafe_allow_html=True)
        
        # Position table
        with st.expander("📊 Full Position Details"):
            display_positions = positions.copy()
            display_positions['Position Value'] = display_positions['Position Value'].apply(lambda x: f'${x:,.0f}')
            display_positions['PnL Daily'] = display_positions['PnL Daily'].apply(lambda x: f'${x:+,.0f}')
            display_positions['VaR Contribution'] = display_positions['VaR Contribution'].apply(lambda x: f'${x:,.0f}')
            display_positions['Weight'] = display_positions['Weight'].apply(lambda x: f'{x:.1%}')
            
            st.dataframe(display_positions, use_container_width=True)
    
    def run(self):
        """Run the real-time dashboard."""
        # Render header
        self.render_header()
        
        # Render sidebar and get config
        config = self.render_sidebar()
        
        # Main dashboard content based on view level
        if config['view_level'] == 'Executive':
            # Executive summary - high level only
            self.render_key_metrics()
            
            col1, col2 = st.columns([2, 1])
            with col1:
                self.render_var_chart()
            with col2:
                self.render_alert_console(config)
            
            self.render_stress_test_results(config)
        
        elif config['view_level'] == 'Risk Manager':
            # Risk manager - detailed risk metrics
            self.render_key_metrics()
            
            tab1, tab2, tab3, tab4 = st.tabs([
                "VaR Analysis", "Greeks", "Stress Tests", "Alerts"
            ])
            
            with tab1:
                self.render_var_chart()
                self.render_position_risk()
            
            with tab2:
                self.render_greeks_dashboard()
            
            with tab3:
                self.render_stress_test_results(config)
            
            with tab4:
                self.render_alert_console(config)
        
        elif config['view_level'] == 'Trader':
            # Trader view - position focus
            col1, col2 = st.columns(2)
            with col1:
                self.render_key_metrics()
            with col2:
                self.render_alert_console(config)
            
            self.render_position_risk()
            self.render_greeks_dashboard()
        
        else:
            # Analyst view - full details
            self.render_key_metrics()
            
            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "VaR", "Greeks", "Stress", "Positions", "Alerts"
            ])
            
            with tab1:
                self.render_var_chart()
            
            with tab2:
                self.render_greeks_dashboard()
            
            with tab3:
                self.render_stress_test_results(config)
            
            with tab4:
                self.render_position_risk()
            
            with tab5:
                self.render_alert_console(config)
        
        # Auto-refresh logic
        if st.session_state.auto_refresh:
            time.sleep(st.session_state.refresh_interval)
            st.rerun()

# Run the dashboard
if __name__ == "__main__":
    dashboard = RealtimeRiskDashboard()
    dashboard.run()