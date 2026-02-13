# backend/app/services/var_engine.py
import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class VaREngine:
    """Value at Risk calculation engine with multiple methodologies."""
    
    def __init__(self, portfolio_df: pd.DataFrame, historical_prices: pd.DataFrame):
        """
        Initialize VaR engine with portfolio and historical price data.
        
        Args:
            portfolio_df: DataFrame with columns ['instrument_id', 'quantity', 'current_price']
            historical_prices: DataFrame with dates as index, instruments as columns
        """
        self.portfolio = portfolio_df
        self.prices = historical_prices
        self.returns = self._calculate_returns()
        self.portfolio_value = (portfolio_df['quantity'] * portfolio_df['current_price']).sum()
        
    def _calculate_returns(self) -> pd.DataFrame:
        """Calculate daily returns from price data."""
        return self.prices.pct_change().dropna()
    
    def calculate_historical_var(
        self, 
        confidence: float = 0.95, 
        horizon: int = 1
    ) -> Dict[str, float]:
        """
        Calculate VaR using historical simulation method.
        
        Args:
            confidence: Confidence level (e.g., 0.95 for 95% VaR)
            horizon: Time horizon in days
        
        Returns:
            Dictionary with VaR metrics
        """
        # Get portfolio returns
        portfolio_returns = self._calculate_portfolio_returns()
        
        # Scale to horizon (sqrt of time rule)
        scaled_returns = portfolio_returns * np.sqrt(horizon)
        
        # Calculate VaR at percentile
        var_percentile = (1 - confidence) * 100
        var = np.percentile(scaled_returns, var_percentile)
        
        # Calculate Expected Shortfall (CVaR)
        tail = scaled_returns[scaled_returns <= var]
        cvar = tail.mean() if len(tail) > 0 else var
        
        return {
            'var_absolute': var * self.portfolio_value,
            'var_percent': var,
            'expected_shortfall': cvar * self.portfolio_value,
            'confidence': confidence,
            'horizon': horizon,
            'method': 'historical',
            'portfolio_value': self.portfolio_value
        }
    
    def calculate_parametric_var(
        self,
        confidence: float = 0.95,
        horizon: int = 1
    ) -> Dict[str, float]:
        """
        Calculate VaR using parametric (variance-covariance) method.
        Assumes normally distributed returns.
        """
        # Calculate portfolio volatility
        weights = self._calculate_weights()
        cov_matrix = self.returns.cov()
        
        # Portfolio variance = w^T * Σ * w
        portfolio_variance = weights.T @ cov_matrix @ weights
        portfolio_volatility = np.sqrt(portfolio_variance)
        
        # Portfolio expected return (annualized, convert to daily)
        portfolio_return = (weights * self.returns.mean()).sum()
        
        # Z-score for confidence level
        z_score = norm.ppf(1 - confidence)
        
        # VaR calculation
        var = portfolio_return * horizon + z_score * portfolio_volatility * np.sqrt(horizon)
        
        # For normal distribution, CVaR = -μ + φ(z) * σ / (1-α)
        from scipy.stats import norm
        phi_z = norm.pdf(z_score)
        cvar = -portfolio_return + phi_z * portfolio_volatility / (1 - confidence)
        
        return {
            'var_absolute': abs(var * self.portfolio_value),
            'var_percent': var,
            'expected_shortfall': cvar * self.portfolio_value,
            'confidence': confidence,
            'horizon': horizon,
            'method': 'parametric',
            'portfolio_value': self.portfolio_value
        }
    
    def calculate_monte_carlo_var(
        self,
        confidence: float = 0.95,
        horizon: int = 1,
        n_simulations: int = 10000
    ) -> Dict[str, float]:
        """
        Calculate VaR using Monte Carlo simulation.
        
        Args:
            confidence: Confidence level
            horizon: Time horizon in days
            n_simulations: Number of Monte Carlo scenarios
        """
        # Get portfolio statistics
        portfolio_returns = self._calculate_portfolio_returns()
        mean_return = portfolio_returns.mean()
        std_return = portfolio_returns.std()
        
        # Generate random scenarios (GBM assumption)
        np.random.seed(42)  # For reproducibility
        random_returns = np.random.normal(
            mean_return * horizon,
            std_return * np.sqrt(horizon),
            n_simulations
        )
        
        # Calculate VaR and ES
        var_percentile = (1 - confidence) * 100
        var = np.percentile(random_returns, var_percentile)
        es = random_returns[random_returns <= var].mean()
        
        return {
            'var_absolute': var * self.portfolio_value,
            'var_percent': var,
            'expected_shortfall': es * self.portfolio_value,
            'confidence': confidence,
            'horizon': horizon,
            'method': 'monte_carlo',
            'n_simulations': n_simulations,
            'portfolio_value': self.portfolio_value
        }
    
    def _calculate_portfolio_returns(self) -> pd.Series:
        """Calculate portfolio-level returns based on current positions."""
        weights = self._calculate_weights()
        
        # Weighted average of instrument returns
        portfolio_returns = pd.Series(0.0, index=self.returns.index)
        for instrument_id, weight in weights.items():
            if instrument_id in self.returns.columns:
                portfolio_returns += weight * self.returns[instrument_id]
        
        return portfolio_returns
    
    def _calculate_weights(self) -> pd.Series:
        """Calculate position weights in portfolio."""
        self.portfolio['position_value'] = (
            self.portfolio['quantity'] * self.portfolio['current_price']
        )
        total_value = self.portfolio['position_value'].sum()
        
        weights = {}
        for _, row in self.portfolio.iterrows():
            weights[row['instrument_id']] = row['position_value'] / total_value
        
        return pd.Series(weights)
    
    def calculate_component_var(
        self,
        confidence: float = 0.95,
        method: str = 'historical'
    ) -> pd.DataFrame:
        """
        Calculate VaR contribution by each position (Component VaR).
        
        Component VaR shows how much each position contributes to total portfolio VaR.
        Sum of component VaRs = Total portfolio VaR
        """
        # Calculate total portfolio VaR
        if method == 'historical':
            total_var = self.calculate_historical_var(confidence)['var_absolute']
        elif method == 'parametric':
            total_var = self.calculate_parametric_var(confidence)['var_absolute']
        else:
            total_var = self.calculate_monte_carlo_var(confidence)['var_absolute']
        
        # Calculate component VaR for each position
        component_vars = []
        
        for _, position in self.portfolio.iterrows():
            instrument_id = position['instrument_id']
            
            # Calculate marginal VaR (VaR if we remove this position)
            temp_portfolio = self.portfolio[
                self.portfolio['instrument_id'] != instrument_id
            ].copy()
            
            if len(temp_portfolio) > 0:
                temp_engine = VaREngine(temp_portfolio, self.prices)
                if method == 'historical':
                    marginal_var = temp_engine.calculate_historical_var(confidence)['var_absolute']
                elif method == 'parametric':
                    marginal_var = temp_engine.calculate_parametric_var(confidence)['var_absolute']
                else:
                    marginal_var = temp_engine.calculate_monte_carlo_var(confidence)['var_absolute']
                
                # Component VaR = Total VaR - Marginal VaR
                component_var = total_var - marginal_var
            else:
                component_var = total_var
            
            component_vars.append({
                'instrument_id': instrument_id,
                'component_var': component_var,
                'component_var_percent': (component_var / total_var) * 100
            })
        
        return pd.DataFrame(component_vars)
    
    def backtest_var(
        self,
        var_series: pd.Series,
        actual_returns: pd.Series,
        confidence: float = 0.95
    ) -> Dict[str, float]:
        """
        Backtest VaR predictions against actual returns.
        
        Implements Basel traffic light approach.
        """
        # Align series
        common_dates = var_series.index.intersection(actual_returns.index)
        var_aligned = var_series.loc[common_dates]
        returns_aligned = actual_returns.loc[common_dates]
        
        # Count violations (returns worse than VaR)
        violations = (returns_aligned < var_aligned).sum()
        total_days = len(returns_aligned)
        violation_rate = violations / total_days
        
        # Expected violation rate
        expected_rate = 1 - confidence
        
        # Traffic light test (Basel)
        if violation_rate < expected_rate * 1.2:
            zone = 'Green'  # Good model
        elif violation_rate < expected_rate * 1.5:
            zone = 'Yellow'  # Acceptable but monitor
        else:
            zone = 'Red'  # Poor model, needs revision
        
        return {
            'violations': int(violations),
            'total_days': total_days,
            'violation_rate': violation_rate,
            'expected_rate': expected_rate,
            'zone': zone,
            'pass': zone in ['Green', 'Yellow']
        }