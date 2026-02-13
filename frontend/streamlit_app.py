# frontend/streamlit_app.py - Strategy Selection Dashboard
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# ============ FIX 1: Add matplotlib import (missing) ============
import matplotlib.pyplot as plt

# ============ FIX 2: Improve path handling ============
# Add backend to path - more robust method
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# ============ FIX 3: Add try-except for imports ============
try:
    from backend.app.services.sharpe_analyzer import SharpeAnalyzer
    from backend.app.services.drawdown_analyzer import DrawdownAnalyzer
    from backend.app.services.capacity_estimator import CapacityEstimator
    from backend.app.services.correlation_analyzer import CorrelationAnalyzer
    from backend.app.services.regime_analyzer import RegimeAnalyzer
    MODULES_LOADED = True
except ImportError as e:
    st.error(f"Failed to load backend modules: {e}")
    st.info("Running in demo mode with limited functionality")
    MODULES_LOADED = False

# Page configuration
st.set_page_config(
    page_title="Quantitative Risk Dashboard - Strategy Selection",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 1rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2563EB;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .critical-alert {
        background-color: #FEE2E2;
        border-left: 5px solid #EF4444;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .warning-alert {
        background-color: #FEF3C7;
        border-left: 5px solid #F59E0B;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .info-alert {
        background-color: #DBEAFE;
        border-left: 5px solid #3B82F6;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .stProgress > div > div > div > div {
        background-color: #3B82F6;
    }
    .confidential-footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #E5E7EB;
        color: #6B7280;
        font-size: 0.8rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ============ FIX 4: Initialize session state with defensive coding ============
def initialize_session_state():
    """Initialize session state variables with error handling."""
    
    if 'strategies' not in st.session_state:
        try:
            # Sample strategy data - in production, load from database
            np.random.seed(42)
            dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
            
            # Generate sample strategies with different characteristics
            n_days = len(dates)
            
            # Strategy 1: Trend following (high Sharpe, moderate drawdown)
            returns1 = np.random.normal(0.0005, 0.01, n_days) + 0.0001 * np.sin(np.arange(n_days) * 0.1)
            
            # Strategy 2: Mean reversion (lower Sharpe, lower drawdown)
            returns2 = np.random.normal(0.0003, 0.008, n_days) - 0.00005 * np.sin(np.arange(n_days) * 0.1)
            
            # Strategy 3: Momentum (higher returns, higher volatility)
            returns3 = np.random.normal(0.0007, 0.015, n_days)
            
            # Strategy 4: Arbitrage (low returns, very low volatility)
            returns4 = np.random.normal(0.0002, 0.003, n_days)
            
            # Strategy 5: Carry trade (moderate returns, occasional crashes)
            returns5 = np.random.normal(0.0004, 0.01, n_days)
            crash_idx = np.random.choice(n_days, size=10, replace=False)
            returns5[crash_idx] -= 0.05
            
            st.session_state.strategies = pd.DataFrame({
                'date': dates,
                'Trend_Following': returns1,
                'Mean_Reversion': returns2,
                'Momentum': returns3,
                'Arbitrage': returns4,
                'Carry_Trade': returns5
            }).set_index('date')
            
        except Exception as e:
            st.error(f"Failed to generate sample data: {e}")
            # Create minimal fallback data
            st.session_state.strategies = pd.DataFrame()
    
    if 'selected_strategies' not in st.session_state:
        if not st.session_state.strategies.empty:
            st.session_state.selected_strategies = ['Trend_Following', 'Momentum']
        else:
            st.session_state.selected_strategies = []

# Call initialization
initialize_session_state()

# ============ FIX 5: Initialize analyzers with defensive coding ============
if MODULES_LOADED:
    try:
        sharpe_analyzer = SharpeAnalyzer(risk_free_rate=0.03)
        drawdown_analyzer = DrawdownAnalyzer()
        capacity_estimator = CapacityEstimator(market_impact_model='square_root')
        correlation_analyzer = CorrelationAnalyzer()
        regime_analyzer = RegimeAnalyzer()
    except Exception as e:
        st.error(f"Failed to initialize analyzers: {e}")
        MODULES_LOADED = False

# ============ FIX 6: Add placeholder functions for demo mode ============
if not MODULES_LOADED:
    class PlaceholderAnalyzer:
        def calculate_sharpe(self, *args, **kwargs):
            return {'sharpe_ratio': 0.5, 'mean_return': 0.05, 'volatility': 0.10}
        def sharpe_significance_test(self, *args, **kwargs):
            return {'p_value': 0.01, 'significant_5pct': True}
        def calculate_drawdown_metrics(self, *args, **kwargs):
            return {'max_drawdown_pct': -15.0, 'calmar_ratio': 0.5}
        def compare_drawdowns(self, *args, **kwargs):
            return pd.DataFrame()
        def calculate_drawdowns(self, *args, **kwargs):
            return pd.DataFrame({'drawdown': [0]})
        def drawdown_limit_monitor(self, *args, **kwargs):
            return {'status': 'GREEN', 'alerts': []}
        def estimate_capacity_single_asset(self, *args, **kwargs):
            return {'asset_capacity': 10000000, 'max_position_value': 5000000, 
                   'capacity_by_impact': 8000000, 'estimated_impact_at_capacity': 45}
        def estimate_portfolio_capacity(self, *args, **kwargs):
            return {'portfolio_capacity': 50000000, 'sum_individual_capacities': 70000000,
                   'diversified_capacity': 60000000}
        def calculate_correlation_matrix(self, df):
            n = len(df.columns)
            return pd.DataFrame(np.eye(n), index=df.columns, columns=df.columns)
        def hierarchical_clustering(self, *args, **kwargs):
            return {'linkage_matrix': np.array([])}
        def rolling_correlation(self, df, s1, s2, window=60):
            return pd.DataFrame({'rolling_correlation': [0.5]}), {'mean': 0.5}
    
    sharpe_analyzer = PlaceholderAnalyzer()
    drawdown_analyzer = PlaceholderAnalyzer()
    capacity_estimator = PlaceholderAnalyzer()
    correlation_analyzer = PlaceholderAnalyzer()
    regime_analyzer = PlaceholderAnalyzer()

# Main app
def main():
    st.markdown('<h1 class="main-header">📊 Strategy Selection Dashboard</h1>', unsafe_allow_html=True)
    
    # Check if strategies data exists
    if st.session_state.strategies.empty:
        st.error("No strategy data available. Please check data connection.")
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.markdown('## 🔍 Strategy Screening')
        
        # Strategy universe
        all_strategies = st.session_state.strategies.columns.tolist()
        
        if not all_strategies:
            st.warning("No strategies found")
            st.stop()
        
        # Screening criteria
        st.markdown('### Screening Criteria')
        
        min_sharpe = st.slider('Minimum Sharpe Ratio', 0.0, 3.0, 0.5, 0.1)
        max_drawdown = st.slider('Maximum Drawdown (%)', 5.0, 50.0, 25.0, 1.0)
        min_annual_return = st.slider('Minimum Annual Return (%)', 0.0, 30.0, 5.0, 1.0)
        
        st.markdown('### Strategy Selection')
        
        # ============ FIX 7: Handle case when default strategies not in list ============
        default_selections = [s for s in st.session_state.selected_strategies if s in all_strategies]
        if not default_selections and all_strategies:
            default_selections = [all_strategies[0]]
        
        selected = st.multiselect(
            'Select strategies to compare',
            all_strategies,
            default=default_selections
        )
        
        if selected:
            st.session_state.selected_strategies = selected
        
        st.markdown('---')
        st.markdown('### Risk Settings')
        
        confidence = st.slider('VaR Confidence Level', 0.90, 0.99, 0.95, 0.01)
        var_method = st.selectbox('VaR Method', ['historical', 'parametric', 'monte_carlo'])
        
        st.markdown('---')
        st.markdown('**Confidential - Zetheta Algorithms**')
        st.markdown('*Private & Confidential - Not for Distribution*')
    
    # ============ FIX 8: Check if any strategies selected ============
    if not st.session_state.selected_strategies:
        st.warning("Please select at least one strategy to analyze")
        st.stop()
    
    # Main content
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Strategy Ranking", 
        "🔗 Correlation Analysis", 
        "💰 Capacity Estimation",
        "📉 Drawdown Analysis",
        "🎯 Strategy Comparison"
    ])
    
    with tab1:
        render_strategy_ranking(min_sharpe, max_drawdown, min_annual_return)
    
    with tab2:
        render_correlation_analysis()
    
    with tab3:
        render_capacity_estimation()
    
    with tab4:
        render_drawdown_analysis()
    
    with tab5:
        render_strategy_comparison()
    
    # Confidential footer
    st.markdown('<div class="confidential-footer">⚠️ STRICTLY CONFIDENTIAL - Property of Zetheta Algorithms Private Limited. All work product remains proprietary and confidential. NOT FOR DISTRIBUTION.</div>', unsafe_allow_html=True)

def render_strategy_ranking(min_sharpe, max_drawdown, min_annual_return):
    st.markdown('<h2 class="section-header">📈 Strategy Ranking Dashboard</h2>', unsafe_allow_html=True)
    
    # Calculate metrics for all strategies
    strategies_returns = st.session_state.strategies
    
    if strategies_returns.empty:
        st.warning("No strategy data available")
        return
    
    metrics_list = []
    
    for col in strategies_returns.columns:
        returns = strategies_returns[col].dropna()
        
        if len(returns) < 10:  # Need minimum data points
            continue
        
        try:
            # Sharpe ratio
            sharpe_metrics = sharpe_analyzer.calculate_sharpe(returns)
            sharpe_test = sharpe_analyzer.sharpe_significance_test(returns)
            
            # Drawdown
            dd_metrics = drawdown_analyzer.calculate_drawdown_metrics(returns)
            
            # Annual return and volatility
            ann_return = returns.mean() * 252
            ann_vol = returns.std() * np.sqrt(252)
            
            metrics_list.append({
                'Strategy': col,
                'Sharpe Ratio': sharpe_metrics.get('sharpe_ratio', 0),
                'Annual Return (%)': ann_return * 100,
                'Annual Volatility (%)': ann_vol * 100,
                'Max Drawdown (%)': dd_metrics.get('max_drawdown_pct', 0),
                'Calmar Ratio': dd_metrics.get('calmar_ratio', 0),
                'Sharpe p-value': sharpe_test.get('p_value', 1.0),
                'Significant': sharpe_test.get('significant_5pct', False),
                'Win Rate (%)': (returns > 0).mean() * 100
            })
        except Exception as e:
            st.warning(f"Could not calculate metrics for {col}: {e}")
            continue
    
    if not metrics_list:
        st.warning("No valid strategy metrics calculated")
        return
    
    metrics_df = pd.DataFrame(metrics_list)
    
    # Apply filters
    filtered_df = metrics_df[
        (metrics_df['Sharpe Ratio'] >= min_sharpe) &
        (metrics_df['Max Drawdown (%)'] >= -max_drawdown) &
        (metrics_df['Annual Return (%)'] >= min_annual_return)
    ]
    
    if filtered_df.empty:
        st.info("No strategies match the selected criteria. Try adjusting filters.")
        return
    
    # Sort by Sharpe ratio
    filtered_df = filtered_df.sort_values('Sharpe Ratio', ascending=False)
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Strategies Analyzed", 
            len(metrics_df)
        )
    
    with col2:
        st.metric(
            "Passing Filters", 
            len(filtered_df),
            delta=f"{len(filtered_df) - len(metrics_df)}"
        )
    
    with col3:
        top_strategy = filtered_df.iloc[0]['Strategy'] if not filtered_df.empty else "None"
        st.metric("Top Strategy", top_strategy)
    
    with col4:
        top_sharpe = filtered_df.iloc[0]['Sharpe Ratio'] if not filtered_df.empty else 0
        st.metric("Top Sharpe Ratio", f"{top_sharpe:.2f}")
    
    # Strategy ranking table
    st.markdown('### 📋 Strategy Ranking')
    
    # Color formatting
    def color_sharpe(val):
        if val >= 1.0:
            return 'background-color: #86EFAC'
        elif val >= 0.5:
            return 'background-color: #FDE047'
        else:
            return 'background-color: #FCA5A5'
    
    # ============ FIX 9: Fix pandas styling deprecation ============
    # Applymap is deprecated, use map instead
    styled_df = filtered_df.style.map(color_sharpe, subset=['Sharpe Ratio'])
    styled_df = styled_df.format({
        'Sharpe Ratio': '{:.2f}',
        'Annual Return (%)': '{:.1f}',
        'Annual Volatility (%)': '{:.1f}',
        'Max Drawdown (%)': '{:.1f}',
        'Calmar Ratio': '{:.2f}',
        'Sharpe p-value': '{:.3f}',
        'Win Rate (%)': '{:.1f}'
    })
    
    st.dataframe(styled_df, use_container_width=True)
    
    # Performance comparison chart
    if not filtered_df.empty:
        st.markdown('### 📊 Performance Comparison')
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Sharpe Ratio',
            x=filtered_df['Strategy'],
            y=filtered_df['Sharpe Ratio'],
            marker_color='#3B82F6',
            yaxis='y'
        ))
        
        fig.add_trace(go.Scatter(
            name='Annual Return (%)',
            x=filtered_df['Strategy'],
            y=filtered_df['Annual Return (%)'],
            marker_color='#10B981',
            yaxis='y2',
            mode='markers+lines',
            marker_size=10
        ))
        
        fig.update_layout(
            title='Strategy Risk-Return Profile',
            yaxis=dict(title='Sharpe Ratio', side='left'),
            yaxis2=dict(title='Annual Return (%)', side='right', overlaying='y'),
            height=400,
            hovermode='x unified',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        
        st.plotly_chart(fig, use_container_width=True)

def render_correlation_analysis():
    st.markdown('<h2 class="section-header">🔗 Strategy Correlation Analysis</h2>', unsafe_allow_html=True)
    
    if not st.session_state.selected_strategies:
        st.warning("No strategies selected")
        return
    
    # ============ FIX: Ensure we only use columns that exist ============
    available_cols = [col for col in st.session_state.selected_strategies 
                     if col in st.session_state.strategies.columns]
    
    if len(available_cols) < 2:
        st.warning("Select at least 2 strategies for correlation analysis")
        return
    
    strategies_returns = st.session_state.strategies[available_cols]
    
    # Calculate correlation matrix
    try:
        corr_matrix = correlation_analyzer.calculate_correlation_matrix(strategies_returns)
    except Exception as e:
        st.error(f"Error calculating correlation matrix: {e}")
        return
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('### Correlation Heatmap')
        
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1,
            aspect='auto'
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('### Correlation Statistics')
        
        # Average correlation
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        stacked = upper_tri.stack()
        
        if not stacked.empty:
            avg_corr = stacked.mean()
            min_corr = stacked.min()
            max_corr = stacked.max()
            
            st.metric("Average Correlation", f"{avg_corr:.3f}")
            st.metric("Min Correlation", f"{min_corr:.3f}")
            st.metric("Max Correlation", f"{max_corr:.3f}")
            
            # Diversification score
            n = len(corr_matrix)
            if n > 1:
                diversification_score = 1 - (avg_corr * (n-1)) / (1 + avg_corr * (n-1))
                st.metric("Diversification Score", f"{diversification_score:.3f}")
        else:
            st.info("Insufficient data for correlation statistics")
    
    # Hierarchical clustering
    st.markdown('### 🌳 Strategy Clustering')
    
    try:
        cluster_result = correlation_analyzer.hierarchical_clustering(
            strategies_returns, 
            n_clusters=min(3, len(strategies_returns.columns))
        )
        
        if cluster_result.get('linkage_matrix') is not None and len(cluster_result['linkage_matrix']) > 0:
            from scipy.cluster.hierarchy import dendrogram
            
            fig, ax = plt.subplots(figsize=(10, 6))
            dendrogram(
                cluster_result['linkage_matrix'], 
                labels=strategies_returns.columns,
                ax=ax,
                leaf_rotation=45
            )
            
            st.pyplot(fig)
            plt.close(fig)  # Clean up memory
        else:
            st.info("Could not generate dendrogram")
    except Exception as e:
        st.info(f"Clustering not available: {e}")
    
    # Rolling correlation
    if len(strategies_returns.columns) >= 2:
        st.markdown('### 📈 Rolling Correlation')
        
        # Generate pairs
        pairs = []
        cols = strategies_returns.columns.tolist()
        for i, s1 in enumerate(cols):
            for s2 in cols[i+1:]:
                pairs.append(f"{s1} - {s2}")
        
        if pairs:
            pair = st.selectbox('Select strategy pair', pairs)
            s1, s2 = pair.split(' - ')
            
            try:
                rolling_df, stats = correlation_analyzer.rolling_correlation(
                    strategies_returns, s1, s2, window=60
                )
                
                if not rolling_df.empty:
                    fig = px.line(
                        rolling_df, 
                        y='rolling_correlation',
                        title=f'Rolling Correlation: {s1} vs {s2}',
                        labels={'rolling_correlation': 'Correlation', 'index': 'Date'}
                    )
                    
                    fig.add_hline(
                        y=stats.get('mean', 0.5), 
                        line_dash="dash", 
                        annotation_text=f"Mean: {stats.get('mean', 0.5):.2f}"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No rolling correlation data available")
            except Exception as e:
                st.warning(f"Could not calculate rolling correlation: {e}")

# ============ FIX: Complete the truncated function ============
def render_capacity_estimation():
    st.markdown('<h2 class="section-header">💰 Strategy Capacity Estimation</h2>', unsafe_allow_html=True)
    
    if not st.session_state.selected_strategies:
        st.warning("No strategies selected")
        return
    
    available_strategies = [s for s in st.session_state.selected_strategies 
                           if s in st.session_state.strategies.columns]
    
    if not available_strategies:
        st.warning("Selected strategies not found")
        return
    
    st.markdown('''
    Capacity estimation models the maximum assets a strategy can manage 
    before market impact degrades performance.
    ''')
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        turnover = st.slider('Daily Turnover (%)', 1.0, 50.0, 20.0, 1.0, key='capacity_turnover') / 100
    with col2:
        max_impact = st.slider('Max Impact (bps)', 10, 100, 50, 5, key='capacity_impact')
    with col3:
        adv_multiple = st.slider('Position Limit (% of ADV)', 1.0, 20.0, 10.0, 1.0, key='capacity_adv') / 100
    
    # Sample ADV data - in production, load from database
    adv_data = {
        'Trend_Following': 5_000_000,
        'Mean_Reversion': 10_000_000,
        'Momentum': 3_000_000,
        'Arbitrage': 2_000_000,
        'Carry_Trade': 8_000_000
    }
    
    price_data = {
        'Trend_Following': 100,
        'Mean_Reversion': 50,
        'Momentum': 150,
        'Arbitrage': 200,
        'Carry_Trade': 75
    }
    
    capacity_results = []
    
    for strategy in available_strategies:
        if strategy in adv_data:
            try:
                cap = capacity_estimator.estimate_capacity_single_asset(
                    avg_daily_volume=adv_data[strategy],
                    price=price_data[strategy],
                    turnover=turnover,
                    max_impact_bps=max_impact,
                    position_limit_pct=adv_multiple
                )
                
                cap['strategy'] = strategy
                capacity_results.append(cap)
            except Exception as e:
                st.warning(f"Could not estimate capacity for {strategy}: {e}")
    
    if capacity_results:
        capacity_df = pd.DataFrame(capacity_results)
        
        # Display capacity chart
        fig = px.bar(
            capacity_df,
            x='strategy',
            y='asset_capacity',
            title='Estimated Strategy Capacity (USD)',
            labels={'asset_capacity': 'Capacity ($)', 'strategy': 'Strategy'},
            color='asset_capacity',
            color_continuous_scale='Viridis'
        )
        
        fig.update_layout(yaxis_tickformat='$,.0f')
        st.plotly_chart(fig, use_container_width=True)
        
        # Capacity table
        st.markdown('### Capacity Details')
        
        display_df = capacity_df[['strategy', 'asset_capacity', 'max_position_value', 
                                 'capacity_by_impact', 'estimated_impact_at_capacity']].copy()
        
        display_df['asset_capacity'] = display_df['asset_capacity'].apply(lambda x: f'${x:,.0f}')
        display_df['max_position_value'] = display_df['max_position_value'].apply(lambda x: f'${x:,.0f}')
        display_df['capacity_by_impact'] = display_df['capacity_by_impact'].apply(lambda x: f'${x:,.0f}')
        display_df['estimated_impact_at_capacity'] = display_df['estimated_impact_at_capacity'].apply(lambda x: f'{x:.1f} bps')
        
        st.dataframe(display_df, use_container_width=True)
        
        # Portfolio capacity
        if len(capacity_df) > 0:
            positions_df = pd.DataFrame({
                'instrument_id': capacity_df['strategy'],
                'adv': [adv_data.get(s, 1_000_000) for s in capacity_df['strategy']],
                'price': [price_data.get(s, 100) for s in capacity_df['strategy']],
                'weight': [1/len(capacity_df)] * len(capacity_df)
            })
            
            try:
                port_cap = capacity_estimator.estimate_portfolio_capacity(
                    positions_df,
                    turnover=turnover,
                    max_impact_bps=max_impact
                )
                
                st.markdown('### Portfolio Capacity')
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Portfolio Capacity", f"${port_cap.get('portfolio_capacity', 0):,.0f}")
                with col2:
                    st.metric("Sum Individual Capacities", f"${port_cap.get('sum_individual_capacities', 0):,.0f}")
                with col3:
                    div_benefit = port_cap.get('diversified_capacity', 0) / port_cap.get('sum_individual_capacities', 1)
                    st.metric("Diversification Benefit", f"{div_benefit:.1%}")
            except Exception as e:
                st.warning(f"Could not estimate portfolio capacity: {e}")
    else:
        st.info("No capacity estimates available for selected strategies")

def render_drawdown_analysis():
    st.markdown('<h2 class="section-header">📉 Drawdown Analysis</h2>', unsafe_allow_html=True)
    
    if not st.session_state.selected_strategies:
        st.warning("No strategies selected")
        return
    
    available_strategies = [s for s in st.session_state.selected_strategies 
                           if s in st.session_state.strategies.columns]
    
    if not available_strategies:
        st.warning("Selected strategies not found")
        return
    
    strategies_returns = st.session_state.strategies[available_strategies]
    
    try:
        # Drawdown comparison
        dd_comparison = drawdown_analyzer.compare_drawdowns(
            {col: strategies_returns[col] for col in strategies_returns.columns}
        )
        
        # Drawdown chart
        st.markdown('### Drawdown History')
        
        fig = go.Figure()
        
        for strategy in available_strategies:
            dd_df = drawdown_analyzer.calculate_drawdowns(strategies_returns[strategy])
            
            if not dd_df.empty and 'drawdown' in dd_df.columns:
                fig.add_trace(go.Scatter(
                    x=dd_df.index,
                    y=dd_df['drawdown'] * 100,
                    name=strategy,
                    mode='lines'
                ))
        
        fig.update_layout(
            title='Strategy Drawdowns',
            xaxis_title='Date',
            yaxis_title='Drawdown (%)',
            height=400,
            hovermode='x unified',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Drawdown metrics table
        if not dd_comparison.empty:
            st.markdown('### Drawdown Metrics')
            
            display_dd = dd_comparison.copy()
            for col in ['max_drawdown_pct', 'avg_drawdown_pct', 'current_drawdown_pct', 
                        'cdar_95', 'ulcer_index']:
                if col in display_dd.columns:
                    display_dd[col] = display_dd[col].apply(lambda x: f'{x:.1f}%')
            
            if 'calmar_ratio' in display_dd.columns:
                display_dd['calmar_ratio'] = display_dd['calmar_ratio'].apply(lambda x: f'{x:.2f}')
            
            st.dataframe(display_dd, use_container_width=True)
        else:
            st.info("No drawdown metrics available")
        
        # Current drawdown monitoring
        st.markdown('### Current Drawdown Status')
        
        for strategy in available_strategies[:3]:  # Limit to first 3
            returns = strategies_returns[strategy]
            try:
                monitor = drawdown_analyzer.drawdown_limit_monitor(
                    returns,
                    max_drawdown_limit=-0.20,
                    recovery_days_limit=60
                )
                
                status_color = {
                    'GREEN': '🟢',
                    'YELLOW': '🟡',
                    'RED': '🔴',
                    'BLACK': '⚫'
                }.get(monitor.get('status', 'UNKNOWN'), '⚪')
                
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    st.markdown(f"**{strategy}** {status_color}")
                with col2:
                    current_dd = monitor.get('current_drawdown', 0) * 100
                    st.markdown(f"Drawdown: {current_dd:.1f}%")
                with col3:
                    st.markdown(f"Status: {monitor.get('status', 'UNKNOWN')}")
            except Exception as e:
                st.warning(f"Could not monitor {strategy}: {e}")
                
    except Exception as e:
        st.error(f"Error in drawdown analysis: {e}")

def render_strategy_comparison():
    st.markdown('<h2 class="section-header">🎯 Strategy Comparison</h2>', unsafe_allow_html=True)
    
    if not st.session_state.selected_strategies:
        st.warning("No strategies selected")
        return
    
    available_strategies = [s for s in st.session_state.selected_strategies 
                           if s in st.session_state.strategies.columns]
    
    if len(available_strategies) < 2:
        st.warning("Select at least 2 strategies for comparison")
        return
    
    strategies_returns = st.session_state.strategies[available_strategies]
    
    # Cumulative returns chart
    st.markdown('### Cumulative Performance')
    
    cum_returns = (1 + strategies_returns).cumprod()
    
    fig = px.line(
        cum_returns,
        title='Cumulative Returns (Base 100)',
        labels={'value': 'Cumulative Return', 'date': 'Date', 'variable': 'Strategy'}
    )
    
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", annotation_text="Initial Capital")
    fig.update_layout(height=400, hovermode='x unified')
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Risk-return scatter plot
    st.markdown('### Risk-Return Profile')
    
    metrics_list = []
    for col in strategies_returns.columns:
        returns = strategies_returns[col].dropna()
        
        if len(returns) > 0:
            ann_return = returns.mean() * 252 * 100
            ann_vol = returns.std() * np.sqrt(252) * 100
            sharpe = ann_return / ann_vol if ann_vol > 0 else 0
            
            metrics_list.append({
                'Strategy': col,
                'Annual Return (%)': ann_return,
                'Annual Volatility (%)': ann_vol,
                'Sharpe Ratio': sharpe
            })
    
    if metrics_list:
        metrics_df = pd.DataFrame(metrics_list)
        
        fig = px.scatter(
            metrics_df,
            x='Annual Volatility (%)',
            y='Annual Return (%)',
            size='Sharpe Ratio',
            color='Strategy',
            text='Strategy',
            title='Risk-Return Tradeoff',
            size_max=30
        )
        
        fig.update_traces(textposition='top center')
        fig.update_layout(height=400)
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Monthly returns heatmap
    st.markdown('### Monthly Returns Heatmap')
    
    selected_strategy = st.selectbox(
        'Select strategy for monthly heatmap',
        available_strategies,
        key='monthly_heatmap'
    )
    
    try:
        monthly_returns = strategies_returns[selected_strategy].resample('M').apply(
            lambda x: (1 + x).prod() - 1
        )
        
        monthly_pivot = pd.pivot_table(
            pd.DataFrame({
                'Year': monthly_returns.index.year,
                'Month': monthly_returns.index.month,
                'Return': monthly_returns.values * 100
            }),
            values='Return',
            index='Month',
            columns='Year',
            aggfunc='mean'
        )
        
        fig = px.imshow(
            monthly_pivot,
            text_auto='.1f',
            aspect='auto',
            color_continuous_scale='RdYlGn',
            title=f'{selected_strategy} - Monthly Returns (%)'
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.warning(f"Could not generate monthly heatmap: {e}")
    
    # Strategy comparison table
    st.markdown('### Strategy Comparison Matrix')
    
    if metrics_list:
        comparison_df = pd.DataFrame(metrics_list)
        comparison_df['Annual Return (%)'] = comparison_df['Annual Return (%)'].apply(lambda x: f'{x:.1f}%')
        comparison_df['Annual Volatility (%)'] = comparison_df['Annual Volatility (%)'].apply(lambda x: f'{x:.1f}%')
        comparison_df['Sharpe Ratio'] = comparison_df['Sharpe Ratio'].apply(lambda x: f'{x:.2f}')
        
        st.dataframe(comparison_df, use_container_width=True)

# Run the app
if __name__ == "__main__":
    main()