# backend/app/services/sharpe_analyzer.py
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings

class SharpeAnalyzer:
    """Sharpe ratio calculation and significance testing."""
    
    def __init__(self, risk_free_rate: float = 0.0):
        """
        Initialize Sharpe analyzer.
        
        Args:
            risk_free_rate: Annual risk-free rate (default 0.0 for simplicity)
        """
        self.risk_free_rate = risk_free_rate
    
    def calculate_sharpe(
        self,
        returns: pd.Series,
        periods_per_year: int = 252,
        method: str = 'standard'
    ) -> Dict[str, float]:
        """
        Calculate Sharpe ratio from returns series.
        
        Args:
            returns: Daily/weekly/monthly returns
            periods_per_year: Number of periods in a year (252 for daily)
            method: 'standard' or 'adjusted' (for skewness/kurtosis)
        
        Returns:
            Dictionary with Sharpe metrics
        """
        # Convert to numpy array for calculations
        returns_array = returns.dropna().values
        
        # Calculate excess returns
        daily_rf = (1 + self.risk_free_rate) ** (1/periods_per_year) - 1
        excess_returns = returns_array - daily_rf
        
        # Basic statistics
        mean_excess = np.mean(excess_returns)
        std_excess = np.std(excess_returns, ddof=1)
        
        # Standard Sharpe ratio
        sharpe_annualized = (mean_excess / std_excess) * np.sqrt(periods_per_year) if std_excess > 0 else 0
        
        result = {
            'sharpe_ratio': sharpe_annualized,
            'mean_return': np.mean(returns_array) * periods_per_year,
            'volatility': np.std(returns_array, ddof=1) * np.sqrt(periods_per_year),
            'excess_return': mean_excess * periods_per_year,
            'n_periods': len(returns_array),
            'periods_per_year': periods_per_year
        }
        
        # Adjusted Sharpe (Lo, 2002) - accounts for autocorrelation
        if method == 'adjusted':
            # Estimate autocorrelation
            autocorr = pd.Series(returns_array).autocorr(lag=1) if len(returns_array) > 1 else 0
            adjustment = np.sqrt((1 + autocorr) / (1 - autocorr)) if autocorr < 1 else 1
            sharpe_adjusted = sharpe_annualized / adjustment
            result['sharpe_ratio_adjusted'] = sharpe_adjusted
            result['autocorrelation'] = autocorr
        
        return result
    
    def sharpe_significance_test(
        self,
        returns: pd.Series,
        null_hypothesis: float = 0.0,
        periods_per_year: int = 252
    ) -> Dict[str, float]:
        """
        Test if Sharpe ratio is significantly different from null hypothesis.
        
        Uses Jobson-Korkie test with Memmel correction.
        
        Args:
            returns: Return series
            null_hypothesis: Null hypothesis Sharpe value (usually 0)
            periods_per_year: Annualization factor
        
        Returns:
            Dictionary with test statistics and p-value
        """
        returns_array = returns.dropna().values
        n = len(returns_array)
        
        # Calculate Sharpe
        daily_rf = (1 + self.risk_free_rate) ** (1/periods_per_year) - 1
        excess_returns = returns_array - daily_rf
        
        mean_excess = np.mean(excess_returns)
        std_excess = np.std(excess_returns, ddof=1)
        sharpe = mean_excess / std_excess
        
        # Jobson-Korkie test statistic with Memmel correction
        # For H0: Sharpe = null_hypothesis (annualized)
        sharpe_annualized = sharpe * np.sqrt(periods_per_year)
        null_annualized = null_hypothesis
        
        # Calculate moments
        mu3 = np.mean((excess_returns - mean_excess) ** 3)
        mu4 = np.mean((excess_returns - mean_excess) ** 4)
        
        # Asymptotic variance of Sharpe ratio
        var_sharpe = (1 + 0.5 * sharpe**2 - mu3 * sharpe + (mu4 - 3) / 4 * sharpe**2) / n
        
        # Test statistic (annualized)
        se = np.sqrt(var_sharpe) * np.sqrt(periods_per_year)
        test_stat = (sharpe_annualized - null_annualized) / se if se > 0 else 0
        
        # Two-sided p-value
        p_value = 2 * (1 - stats.norm.cdf(abs(test_stat)))
        
        return {
            'sharpe_annualized': sharpe_annualized,
            'test_statistic': test_stat,
            'p_value': p_value,
            'significant_5pct': p_value < 0.05,
            'significant_1pct': p_value < 0.01,
            'null_hypothesis': null_hypothesis,
            'n_observations': n
        }
    
    def bootstrap_sharpe_confidence(
        self,
        returns: pd.Series,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        periods_per_year: int = 252
    ) -> Dict[str, float]:
        """
        Calculate confidence intervals for Sharpe ratio using bootstrap.
        
        Args:
            returns: Return series
            n_bootstrap: Number of bootstrap samples
            confidence_level: Confidence level (e.g., 0.95)
            periods_per_year: Annualization factor
        
        Returns:
            Dictionary with confidence intervals
        """
        returns_array = returns.dropna().values
        n = len(returns_array)
        daily_rf = (1 + self.risk_free_rate) ** (1/periods_per_year) - 1
        
        # Bootstrap Sharpe ratios
        bootstrapped_sharpes = []
        
        np.random.seed(42)
        for _ in range(n_bootstrap):
            # Resample with replacement
            sample = np.random.choice(returns_array, size=n, replace=True)
            excess_sample = sample - daily_rf
            mean_sample = np.mean(excess_sample)
            std_sample = np.std(excess_sample, ddof=1)
            
            if std_sample > 0:
                sharpe = (mean_sample / std_sample) * np.sqrt(periods_per_year)
                bootstrapped_sharpes.append(sharpe)
        
        # Calculate percentiles
        lower_percentile = (1 - confidence_level) / 2 * 100
        upper_percentile = (1 + confidence_level) / 2 * 100
        
        return {
            'sharpe_estimate': self.calculate_sharpe(returns, periods_per_year)['sharpe_ratio'],
            'ci_lower': np.percentile(bootstrapped_sharpes, lower_percentile),
            'ci_upper': np.percentile(bootstrapped_sharpes, upper_percentile),
            'confidence_level': confidence_level,
            'n_bootstrap': n_bootstrap
        }
    
    def rolling_sharpe(
        self,
        returns: pd.Series,
        window: int = 252,
        periods_per_year: int = 252
    ) -> pd.DataFrame:
        """
        Calculate rolling Sharpe ratio over time.
        
        Args:
            returns: Return series
            window: Rolling window size
            periods_per_year: Annualization factor
        
        Returns:
            DataFrame with rolling Sharpe
        """
        rolling_means = returns.rolling(window).mean()
        rolling_stds = returns.rolling(window).std()
        daily_rf = (1 + self.risk_free_rate) ** (1/periods_per_year) - 1
        
        rolling_sharpe = (rolling_means - daily_rf) / rolling_stds * np.sqrt(periods_per_year)
        
        result = pd.DataFrame({
            'rolling_sharpe': rolling_sharpe,
            'rolling_return': rolling_means * periods_per_year,
            'rolling_vol': rolling_stds * np.sqrt(periods_per_year)
        })
        
        return result
    
    def compare_strategies(
        self,
        strategies: Dict[str, pd.Series],
        periods_per_year: int = 252
    ) -> pd.DataFrame:
        """
        Compare Sharpe ratios across multiple strategies.
        
        Args:
            strategies: Dict of strategy name -> return series
            periods_per_year: Annualization factor
        
        Returns:
            DataFrame with comparison metrics
        """
        results = []
        
        for name, returns in strategies.items():
            # Basic Sharpe
            sharpe_metrics = self.calculate_sharpe(returns, periods_per_year)
            
            # Significance test
            sig_test = self.sharpe_significance_test(returns, periods_per_year=periods_per_year)
            
            # Bootstrap CI
            ci = self.bootstrap_sharpe_confidence(returns, periods_per_year=periods_per_year)
            
            results.append({
                'strategy': name,
                'sharpe_ratio': sharpe_metrics['sharpe_ratio'],
                'annual_return': sharpe_metrics['mean_return'],
                'annual_vol': sharpe_metrics['volatility'],
                'p_value': sig_test['p_value'],
                'significant': sig_test['significant_5pct'],
                'ci_lower': ci['ci_lower'],
                'ci_upper': ci['ci_upper'],
                'n_periods': len(returns.dropna())
            })
        
        df = pd.DataFrame(results)
        
        # Sort by Sharpe ratio
        if not df.empty:
            df = df.sort_values('sharpe_ratio', ascending=False)
        
        return df
    
    def sharpe_hypothesis_test_two_strategies(
        self,
        returns1: pd.Series,
        returns2: pd.Series,
        periods_per_year: int = 252
    ) -> Dict[str, float]:
        """
        Test if Sharpe ratios of two strategies are significantly different.
        
        Uses Jobson-Korkie test for equality of Sharpe ratios.
        """
        # Align returns
        common_index = returns1.dropna().index.intersection(returns2.dropna().index)
        r1 = returns1.loc[common_index].values
        r2 = returns2.loc[common_index].values
        n = len(common_index)
        
        daily_rf = (1 + self.risk_free_rate) ** (1/periods_per_year) - 1
        
        # Calculate excess returns
        x1 = r1 - daily_rf
        x2 = r2 - daily_rf
        
        # Moments
        mu1 = np.mean(x1)
        mu2 = np.mean(x2)
        sigma1 = np.std(x1, ddof=1)
        sigma2 = np.std(x2, ddof=1)
        rho = np.corrcoef(x1, x2)[0, 1]
        
        # Sharpe ratios
        sr1 = mu1 / sigma1 * np.sqrt(periods_per_year)
        sr2 = mu2 / sigma2 * np.sqrt(periods_per_year)
        
        # Jobson-Korkie test statistic
        # Var-cov matrix components
        theta = (sigma1 * sigma2 * rho + 
                0.5 * (mu1**2 * sigma2**2 + mu2**2 * sigma1**2) / (sigma1**2 * sigma2**2) -
                mu1 * mu2 * rho / (sigma1 * sigma2))
        
        # Test statistic
        test_stat = (sr1 - sr2) * np.sqrt(n) / np.sqrt(2 * (1 - rho) + theta**2 / 2)
        
        # p-value
        p_value = 2 * (1 - stats.norm.cdf(abs(test_stat)))
        
        return {
            'sharpe1': sr1,
            'sharpe2': sr2,
            'difference': sr1 - sr2,
            'test_statistic': test_stat,
            'p_value': p_value,
            'significant_5pct': p_value < 0.05,
            'correlation': rho,
            'n_observations': n
        }