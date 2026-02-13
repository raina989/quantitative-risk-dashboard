# backend/app/services/regime_analyzer.py
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from typing import Dict, List, Tuple, Optional
import warnings

class RegimeAnalyzer:
    """Market regime detection and conditional performance analysis."""
    
    def __init__(self):
        """Initialize regime analyzer."""
        self.regime_labels = {}
        self.regime_models = {}
    
    def detect_volatility_regimes(
        self,
        returns: pd.Series,
        n_regimes: int = 3,
        window: int = 21,
        method: str = 'quantile'
    ) -> pd.DataFrame:
        """
        Detect volatility-based regimes.
        
        Args:
            returns: Market returns (e.g., benchmark)
            n_regimes: Number of regimes (typically 3: low/med/high vol)
            window: Rolling window for volatility calculation
            method: 'quantile', 'kmeans', 'gmm'
        
        Returns:
            DataFrame with volatility and regime labels
        """
        # Calculate rolling volatility
        rolling_vol = returns.rolling(window).std() * np.sqrt(252)
        vol_clean = rolling_vol.dropna()
        
        if method == 'quantile':
            # Quantile-based regimes
            labels = pd.qcut(
                vol_clean, 
                q=n_regimes, 
                labels=[f'Vol Regime {i+1}' for i in range(n_regimes)]
            )
            
            # Sort regimes by volatility level
            regime_means = vol_clean.groupby(labels).mean().sort_values()
            sorted_labels = {old: f'Vol {i+1}' for i, old in enumerate(regime_means.index)}
            labels = labels.map(sorted_labels)
            
        elif method == 'kmeans':
            # K-means clustering
            kmeans = KMeans(n_clusters=n_regimes, random_state=42)
            clusters = kmeans.fit_predict(vol_clean.values.reshape(-1, 1))
            
            # Sort clusters by mean volatility
            cluster_means = []
            for i in range(n_regimes):
                mask = clusters == i
                mean_vol = vol_clean[mask].mean()
                cluster_means.append((i, mean_vol))
            
            cluster_means.sort(key=lambda x: x[1])
            cluster_map = {old: f'Vol {i+1}' for i, (old, _) in enumerate(cluster_means)}
            
            labels = pd.Series(index=vol_clean.index, dtype='object')
            for i, c in enumerate(clusters):
                labels.iloc[i] = cluster_map[c]
            
        elif method == 'gmm':
            # Gaussian Mixture Model
            gmm = GaussianMixture(n_components=n_regimes, random_state=42)
            gmm.fit(vol_clean.values.reshape(-1, 1))
            clusters = gmm.predict(vol_clean.values.reshape(-1, 1))
            
            # Sort components by mean
            component_means = gmm.means_.flatten()
            sorted_idx = np.argsort(component_means)
            cluster_map = {old: f'Vol {i+1}' for i, old in enumerate(sorted_idx)}
            
            labels = pd.Series(index=vol_clean.index, dtype='object')
            for i, c in enumerate(clusters):
                labels.iloc[i] = cluster_map[c]
        
        # Create result DataFrame
        result = pd.DataFrame({
            'volatility': vol_clean,
            'regime': labels
        })
        
        # Store regime labels
        self.regime_labels['volatility'] = labels
        self.regime_models['volatility'] = {
            'method': method,
            'n_regimes': n_regimes
        }
        
        return result
    
    def detect_trend_regimes(
        self,
        prices: pd.Series,
        n_regimes: int = 3,
        window: int = 50,
        method: str = 'ma_cross'
    ) -> pd.DataFrame:
        """
        Detect trend-based regimes (bull/bear/sideways).
        
        Args:
            prices: Price series
            n_regimes: Number of regimes
            window: Lookback window
            method: 'ma_cross', 'momentum', 'adx'
        
        Returns:
            DataFrame with trend regime labels
        """
        if method == 'ma_cross':
            # Moving average crossover
            ma_short = prices.rolling(20).mean()
            ma_long = prices.rolling(50).mean()
            
            # Calculate trend strength
            trend_signal = ma_short - ma_long
            trend_strength = trend_signal / prices * 100
            
            # Quantile-based regimes
            trend_clean = trend_strength.dropna()
            
            labels = pd.qcut(
                trend_clean,
                q=n_regimes,
                labels=[f'Trend {i+1}' for i in range(n_regimes)]
            )
            
            # Sort by trend strength
            regime_means = trend_clean.groupby(labels).mean().sort_values()
            sorted_labels = {old: f'Trend {i+1}' for i, old in enumerate(regime_means.index)}
            labels = labels.map(sorted_labels)
            
        elif method == 'momentum':
            # Momentum-based regimes
            momentum = prices.pct_change(periods=window)
            mom_clean = momentum.dropna()
            
            labels = pd.qcut(
                mom_clean,
                q=n_regimes,
                labels=[f'Momentum {i+1}' for i in range(n_regimes)]
            )
            
            regime_means = mom_clean.groupby(labels).mean().sort_values()
            sorted_labels = {old: f'Momentum {i+1}' for i, old in enumerate(regime_means.index)}
            labels = labels.map(sorted_labels)
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        result = pd.DataFrame({
            'trend_signal': trend_clean if method == 'ma_cross' else mom_clean,
            'regime': labels
        })
        
        self.regime_labels['trend'] = labels
        self.regime_models['trend'] = {
            'method': method,
            'n_regimes': n_regimes
        }
        
        return result
    
    def detect_correlation_regimes(
        self,
        returns_df: pd.DataFrame,
        n_regimes: int = 3,
        window: int = 60
    ) -> pd.DataFrame:
        """
        Detect correlation-based regimes (low/med/high correlation).
        
        Args:
            returns_df: DataFrame with multiple asset returns
            n_regimes: Number of regimes
            window: Rolling window for correlation
        
        Returns:
            DataFrame with correlation regime labels
        """
        # Calculate average pairwise correlation
        rolling_corrs = returns_df.rolling(window).corr()
        
        # Extract average correlation for each date
        dates = returns_df.index[window-1:]
        avg_corrs = []
        
        for date in dates:
            corr_matrix = rolling_corrs.loc[date]
            # Average of upper triangle
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            avg_corr = upper_tri.stack().mean()
            avg_corrs.append(avg_corr)
        
        avg_corr_series = pd.Series(avg_corrs, index=dates)
        
        # Quantile-based regimes
        labels = pd.qcut(
            avg_corr_series,
            q=n_regimes,
            labels=[f'Corr Regime {i+1}' for i in range(n_regimes)]
        )
        
        # Sort by correlation level
        regime_means = avg_corr_series.groupby(labels).mean().sort_values()
        sorted_labels = {old: f'Corr {i+1}' for i, old in enumerate(regime_means.index)}
        labels = labels.map(sorted_labels)
        
        result = pd.DataFrame({
            'avg_correlation': avg_corr_series,
            'regime': labels
        })
        
        self.regime_labels['correlation'] = labels
        self.regime_models['correlation'] = {
            'method': 'quantile',
            'n_regimes': n_regimes
        }
        
        return result
    
    def calculate_regime_performance(
        self,
        strategy_returns: pd.Series,
        regime_labels: pd.Series,
        benchmark_returns: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Calculate strategy performance conditional on regime.
        
        Args:
            strategy_returns: Strategy return series
            regime_labels: Series of regime labels (aligned index)
            benchmark_returns: Optional benchmark returns
        
        Returns:
            DataFrame with regime-conditional performance
        """
        # Align indexes
        common_idx = strategy_returns.index.intersection(regime_labels.index)
        aligned_strat = strategy_returns.loc[common_idx]
        aligned_regime = regime_labels.loc[common_idx]
        
        if benchmark_returns is not None:
            aligned_bench = benchmark_returns.loc[common_idx]
        
        results = []
        
        for regime in aligned_regime.unique():
            mask = aligned_regime == regime
            
            regime_strat = aligned_strat[mask]
            
            # Strategy metrics
            ann_return = regime_strat.mean() * 252
            ann_vol = regime_strat.std() * np.sqrt(252)
            sharpe = ann_return / ann_vol if ann_vol > 0 else 0
            cum_return = (1 + regime_strat).prod() - 1
            win_rate = (regime_strat > 0).mean()
            
            metrics = {
                'regime': regime,
                'n_days': len(regime_strat),
                'pct_time': len(regime_strat) / len(aligned_strat),
                'annual_return': ann_return,
                'annual_vol': ann_vol,
                'sharpe_ratio': sharpe,
                'cumulative_return': cum_return,
                'win_rate': win_rate,
                'avg_return': regime_strat.mean(),
                'median_return': regime_strat.median(),
                'max_return': regime_strat.max(),
                'min_return': regime_strat.min(),
                'skew': regime_strat.skew(),
                'kurtosis': regime_strat.kurtosis()
            }
            
            # Benchmark relative metrics
            if benchmark_returns is not None:
                regime_bench = aligned_bench[mask]
                ann_return_bench = regime_bench.mean() * 252
                excess_return = ann_return - ann_return_bench
                
                # Information ratio
                tracking_error = (regime_strat - regime_bench).std() * np.sqrt(252)
                ir = excess_return / tracking_error if tracking_error > 0 else 0
                
                metrics['benchmark_return'] = ann_return_bench
                metrics['excess_return'] = excess_return
                metrics['tracking_error'] = tracking_error
                metrics['information_ratio'] = ir
            
            results.append(metrics)
        
        df = pd.DataFrame(results)
        
        # Sort by annual return or predefined order
        if 'Vol 1' in df['regime'].iloc[0]:
            # Sort volatility regimes by number
            df['regime_num'] = df['regime'].str.extract('(\d+)').astype(int)
            df = df.sort_values('regime_num').drop('regime_num', axis=1)
        else:
            df = df.sort_values('annual_return', ascending=False)
        
        return df
    
    def regime_transition_matrix(
        self,
        regime_labels: pd.Series
    ) -> pd.DataFrame:
        """
        Calculate regime transition probability matrix.
        
        Args:
            regime_labels: Series of regime labels
        
        Returns:
            DataFrame with transition probabilities
        """
        # Get unique regimes sorted
        unique_regimes = sorted(regime_labels.unique())
        n_regimes = len(unique_regimes)
        
        # Initialize transition count matrix
        transition_counts = pd.DataFrame(
            0, 
            index=unique_regimes, 
            columns=unique_regimes
        )
        
        # Count transitions
        for i in range(1, len(regime_labels)):
            from_regime = regime_labels.iloc[i-1]
            to_regime = regime_labels.iloc[i]
            
            if from_regime in unique_regimes and to_regime in unique_regimes:
                transition_counts.loc[from_regime, to_regime] += 1
        
        # Convert to probabilities
        transition_matrix = transition_counts.div(
            transition_counts.sum(axis=1), 
            axis=0
        ).fillna(0)
        
        # Add stability metric
        stability = (transition_matrix.values.diagonal() * 100).mean()
        
        return {
            'transition_matrix': transition_matrix,
            'stability_pct': stability,
            'n_transitions': transition_counts.sum().sum()
        }
    
    def regime_contribution_analysis(
        self,
        strategy_returns: pd.Series,
        regime_labels: pd.Series
    ) -> pd.DataFrame:
        """
        Analyze contribution of each regime to total returns.
        
        Args:
            strategy_returns: Strategy return series
            regime_labels: Series of regime labels
        
        Returns:
            DataFrame with regime contributions
        """
        common_idx = strategy_returns.index.intersection(regime_labels.index)
        aligned_strat = strategy_returns.loc[common_idx]
        aligned_regime = regime_labels.loc[common_idx]
        
        # Calculate cumulative returns
        cum_returns = (1 + aligned_strat).cumprod()
        
        results = []
        
        for regime in aligned_regime.unique():
            mask = aligned_regime == regime
            
            regime_returns = aligned_strat[mask]
            regime_cum_returns = (1 + regime_returns).cumprod()
            
            # Contribution metrics
            total_return = regime_cum_returns.iloc[-1] - 1 if len(regime_cum_returns) > 0 else 0
            contribution_pct = total_return / (cum_returns.iloc[-1] - 1) if cum_returns.iloc[-1] > 1 else 0
            
            results.append({
                'regime': regime,
                'total_return': total_return,
                'contribution_pct': contribution_pct,
                'avg_return': regime_returns.mean(),
                'n_periods': len(regime_returns),
                'pct_time': len(regime_returns) / len(aligned_strat)
            })
        
        df = pd.DataFrame(results)
        
        return df.sort_values('contribution_pct', ascending=False)
    
    def regime_forecast(
        self,
        regime_labels: pd.Series,
        lookback: int = 252,
        horizon: int = 5
    ) -> Dict:
        """
        Simple regime forecast based on transition matrix.
        
        Args:
            regime_labels: Historical regime labels
            lookback: Lookback period for transition estimation
            horizon: Forecast horizon in days
        
        Returns:
            Dictionary with regime probabilities
        """
        # Use recent history for transition matrix
        recent_labels = regime_labels.iloc[-lookback:] if lookback < len(regime_labels) else regime_labels
        
        transition_result = self.regime_transition_matrix(recent_labels)
        transition_matrix = transition_result['transition_matrix']
        
        # Current regime
        current_regime = regime_labels.iloc[-1]
        
        # Forecast next N steps
        forecast = []
        probs = pd.Series(0, index=transition_matrix.columns)
        probs[current_regime] = 1
        
        for step in range(1, horizon + 1):
            probs = probs @ transition_matrix
            forecast.append({
                'step': step,
                'regime_probs': probs.copy()
            })
        
        # Most likely regime at each step
        for f in forecast:
            f['most_likely_regime'] = f['regime_probs'].idxmax()
            f['probability'] = f['regime_probs'].max()
        
        return {
            'forecast': forecast,
            'current_regime': current_regime,
            'transition_matrix': transition_matrix,
            'horizon': horizon
        }