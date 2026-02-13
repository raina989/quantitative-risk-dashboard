# backend/tests/test_var_engine.py
import pytest
import numpy as np
import pandas as pd
from hypothesis import given, strategies as st, settings
from hypothesis.extra.pandas import column, data_frames
from datetime import datetime, timedelta

from backend.app.services.var_engine import VaREngine

@pytest.fixture
def sample_portfolio():
    """Create sample portfolio for testing."""
    return pd.DataFrame({
        'instrument_id': ['AAPL', 'GOOGL', 'MSFT'],
        'quantity': [1000, 500, 800],
        'current_price': [150.0, 2800.0, 330.0]
    })

@pytest.fixture
def sample_prices():
    """Create sample price history."""
    dates = pd.date_range(start='2023-01-01', periods=500, freq='D')
    np.random.seed(42)
    
    prices = pd.DataFrame({
        'AAPL': 150 * (1 + np.random.randn(500).cumsum() * 0.01),
        'GOOGL': 2800 * (1 + np.random.randn(500).cumsum() * 0.015),
        'MSFT': 330 * (1 + np.random.randn(500).cumsum() * 0.012)
    }, index=dates)
    
    return prices

class TestVaREngine:
    """Test suite for VaR calculation engine."""
    
    def test_initialization(self, sample_portfolio, sample_prices):
        """Test engine initialization."""
        engine = VaREngine(sample_portfolio, sample_prices)
        assert engine.portfolio_value > 0
        assert len(engine.returns) > 0
        assert engine.portfolio_value == 1000*150 + 500*2800 + 800*330
    
    def test_historical_var(self, sample_portfolio, sample_prices):
        """Test historical VaR calculation."""
        engine = VaREngine(sample_portfolio, sample_prices)
        result = engine.calculate_historical_var(confidence=0.95)
        
        assert 'var_absolute' in result
        assert 'var_percent' in result
        assert 'expected_shortfall' in result
        assert result['confidence'] == 0.95
        assert result['method'] == 'historical'
        assert result['var_absolute'] > 0
        assert result['expected_shortfall'] >= result['var_absolute']
    
    def test_parametric_var(self, sample_portfolio, sample_prices):
        """Test parametric VaR calculation."""
        engine = VaREngine(sample_portfolio, sample_prices)
        result = engine.calculate_parametric_var(confidence=0.99)
        
        assert result['confidence'] == 0.99
        assert result['method'] == 'parametric'
        assert result['var_absolute'] > 0
    
    def test_monte_carlo_var(self, sample_portfolio, sample_prices):
        """Test Monte Carlo VaR calculation."""
        engine = VaREngine(sample_portfolio, sample_prices)
        result = engine.calculate_monte_carlo_var(
            confidence=0.95,
            n_simulations=1000
        )
        
        assert result['method'] == 'monte_carlo'
        assert result['n_simulations'] == 1000
        assert result['var_absolute'] > 0
    
    def test_component_var(self, sample_portfolio, sample_prices):
        """Test component VaR calculation."""
        engine = VaREngine(sample_portfolio, sample_prices)
        
        # Historical method
        component_df = engine.calculate_component_var(method='historical')
        assert len(component_df) == len(sample_portfolio)
        assert 'component_var' in component_df.columns
        assert 'component_var_percent' in component_df.columns
        
        # Sum of components should equal total VaR
        total_var = engine.calculate_historical_var()['var_absolute']
        assert abs(component_df['component_var'].sum() - total_var) < 1e-6
    
    def test_backtesting(self, sample_portfolio, sample_prices):
        """Test VaR backtesting."""
        engine = VaREngine(sample_portfolio, sample_prices)
        
        # Generate sample VaR predictions and actual returns
        dates = sample_prices.index[1:]
        var_predictions = pd.Series(
            np.random.normal(-0.02, 0.01, len(dates)),
            index=dates
        )
        actual_returns = pd.Series(
            np.random.normal(0.001, 0.015, len(dates)),
            index=dates
        )
        
        result = engine.backtest_var(var_predictions, actual_returns, confidence=0.95)
        
        assert 'violations' in result
        assert 'violation_rate' in result
        assert 'zone' in result
        assert 'pass' in result
        assert result['zone'] in ['Green', 'Yellow', 'Red']
    
    @given(
        st.floats(min_value=0.90, max_value=0.99),
        st.integers(min_value=1, max_value=10)
    )
    def test_var_confidence_levels(self, confidence, horizon, sample_portfolio, sample_prices):
        """Property-based test: VaR should increase with confidence level."""
        engine = VaREngine(sample_portfolio, sample_prices)
        
        var_95 = engine.calculate_historical_var(confidence=0.95)['var_absolute']
        var_99 = engine.calculate_historical_var(confidence=0.99)['var_absolute']
        
        assert var_99 >= var_95
    
    def test_empty_portfolio(self, sample_prices):
        """Test edge case: empty portfolio."""
        empty_portfolio = pd.DataFrame(columns=['instrument_id', 'quantity', 'current_price'])
        engine = VaREngine(empty_portfolio, sample_prices)
        
        result = engine.calculate_historical_var()
        assert result['var_absolute'] == 0
        assert result['portfolio_value'] == 0
    
    @pytest.mark.parametrize("confidence", [0.90, 0.95, 0.975, 0.99])
    def test_multiple_confidence_levels(self, confidence, sample_portfolio, sample_prices):
        """Test VaR at different confidence levels."""
        engine = VaREngine(sample_portfolio, sample_prices)
        result = engine.calculate_historical_var(confidence=confidence)
        
        assert result['confidence'] == confidence
        assert result['var_absolute'] > 0
    
    def test_performance(self, benchmark, sample_portfolio, sample_prices):
        """Performance benchmark test."""
        engine = VaREngine(sample_portfolio, sample_prices)
        
        def calc_var():
            return engine.calculate_historical_var()
        
        # Benchmark should be < 100ms
        result = benchmark(calc_var)
        assert result['var_absolute'] > 0

# backend/tests/test_sharpe_analyzer.py
class TestSharpeAnalyzer:
    """Test suite for Sharpe ratio analyzer."""
    
    def test_sharpe_calculation(self):
        """Test basic Sharpe ratio calculation."""
        from backend.app.services.sharpe_analyzer import SharpeAnalyzer
        
        analyzer = SharpeAnalyzer(risk_free_rate=0.03)
        
        # Generate positive return series
        returns = pd.Series(np.random.normal(0.0005, 0.01, 1000))
        
        result = analyzer.calculate_sharpe(returns)
        
        assert 'sharpe_ratio' in result
        assert 'annual_return' in result
        assert 'volatility' in result
        assert result['sharpe_ratio'] > 0
    
    def test_sharpe_significance(self):
        """Test Sharpe ratio significance testing."""
        from backend.app.services.sharpe_analyzer import SharpeAnalyzer
        
        analyzer = SharpeAnalyzer()
        
        # Strategy with positive returns
        returns_good = pd.Series(np.random.normal(0.001, 0.01, 500))
        result_good = analyzer.sharpe_significance_test(returns_good)
        
        # Strategy with zero returns
        returns_bad = pd.Series(np.random.normal(0, 0.01, 500))
        result_bad = analyzer.sharpe_significance_test(returns_bad)
        
        assert result_good['p_value'] < result_bad['p_value']
        assert 'significant_5pct' in result_good
    
    def test_strategy_comparison(self):
        """Test strategy comparison functionality."""
        from backend.app.services.sharpe_analyzer import SharpeAnalyzer
        
        analyzer = SharpeAnalyzer()
        
        strategies = {
            'Strategy_A': pd.Series(np.random.normal(0.001, 0.01, 500)),
            'Strategy_B': pd.Series(np.random.normal(0.0005, 0.008, 500)),
            'Strategy_C': pd.Series(np.random.normal(0.0002, 0.005, 500))
        }
        
        comparison = analyzer.compare_strategies(strategies)
        
        assert len(comparison) == 3
        assert 'sharpe_ratio' in comparison.columns
        assert 'p_value' in comparison.columns
        assert comparison.iloc[0]['sharpe_ratio'] >= comparison.iloc[-1]['sharpe_ratio']

# backend/tests/test_alert_manager.py
class TestAlertManager:
    """Test suite for alert management system."""
    
    @pytest.fixture
    def alert_manager(self):
        from backend.app.services.alert_manager import AlertManager
        return AlertManager()
    
    def test_var_breach_alert(self, alert_manager):
        """Test VaR breach alert generation."""
        alert = alert_manager.check_var_breach(
            portfolio_id="TEST001",
            strategy_name="Test Strategy",
            var_value=1_800_000,
            var_limit=2_000_000,
            metric_type='var_1d_95'
        )
        
        assert alert is not None
        assert alert.severity.value == 'medium'
        
        # Test critical breach
        alert_critical = alert_manager.check_var_breach(
            portfolio_id="TEST001",
            strategy_name="Test Strategy",
            var_value=2_500_000,
            var_limit=2_000_000
        )
        
        assert alert_critical.severity.value == 'critical'
    
    def test_drawdown_alert(self, alert_manager):
        """Test drawdown limit alerts."""
        alert = alert_manager.check_drawdown_limit(
            portfolio_id="TEST001",
            strategy_name="Test Strategy",
            current_drawdown=-0.18
        )
        
        assert alert is not None
        assert alert.severity.value == 'high'
    
    def test_alert_acknowledgment(self, alert_manager):
        """Test alert acknowledgment workflow."""
        # Create alert
        alert = alert_manager.check_var_breach(
            portfolio_id="TEST001",
            strategy_name="Test Strategy",
            var_value=2_500_000,
            var_limit=2_000_000
        )
        
        # Acknowledge
        result = alert_manager.acknowledge_alert(
            alert.alert_id,
            user="test_user",
            comment="Investigating"
        )
        
        assert result is True
        assert alert.status.value == 'acknowledged'
        assert alert.acknowledged_by == 'test_user'
    
    def test_alert_cooldown(self, alert_manager):
        """Test alert cooldown mechanism."""
        # First alert
        alert1 = alert_manager.check_var_breach(
            portfolio_id="TEST001",
            strategy_name="Test Strategy",
            var_value=2_500_000,
            var_limit=2_000_000
        )
        
        # Second alert immediately after - should be suppressed
        alert2 = alert_manager.check_var_breach(
            portfolio_id="TEST001",
            strategy_name="Test Strategy",
            var_value=2_600_000,
            var_limit=2_000_000
        )
        
        assert alert1 is not None
        assert alert2 is None