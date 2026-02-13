# backend/app/services/drawdown_analyzer.py
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional

class DrawdownAnalyzer:
    """Comprehensive drawdown analysis for strategies."""
    
    def __init__(self):
        """Initialize drawdown analyzer."""
        pass
    
    def calculate_drawdowns(
        self,
        returns: pd.Series,
        geometric: bool = True
    ) -> pd.DataFrame:
        """
        Calculate drawdown series from returns.
        
        Args:
            returns: Return series
            geometric: Use geometric (True) or simple (False) returns
        
        Returns:
            DataFrame with cumulative returns and drawdowns
        """
        # Calculate cumulative returns
        if geometric:
            cum_returns = (1 + returns).cumprod()
            peak = cum_returns.expanding().max()
            drawdown = (cum_returns - peak) / peak
        else:
            cum_returns = returns.cumsum()
            peak = cum_returns.expanding().max()
            drawdown = cum_returns - peak
        
        result = pd.DataFrame({
            'returns': returns,
            'cumulative_returns': cum_returns,
            'peak': peak,
            'drawdown': drawdown,
            'drawdown_pct': drawdown * 100
        })
        
        return result
    
    def get_drawdown_periods(
        self,
        drawdown_df: pd.DataFrame,
        threshold: float = -0.05
    ) -> pd.DataFrame:
        """
        Extract individual drawdown periods.
        
        Args:
            drawdown_df: DataFrame from calculate_drawdowns()
            threshold: Minimum drawdown to consider (e.g., -0.05 = -5%)
        
        Returns:
            DataFrame with drawdown periods
        """
        drawdown_series = drawdown_df['drawdown']
        
        # Find start and end of drawdowns
        in_drawdown = False
        periods = []
        start_idx = None
        
        for i, dd in enumerate(drawdown_series):
            if dd < threshold and not in_drawdown:
                # Start of drawdown
                in_drawdown = True
                start_idx = i
                peak_value = drawdown_df.iloc[i]['peak']
            elif (dd >= 0 or i == len(drawdown_series) - 1) and in_drawdown:
                # End of drawdown
                in_drawdown = False
                end_idx = i
                
                # Extract period
                period_data = drawdown_df.iloc[start_idx:end_idx+1]
                max_dd = period_data['drawdown'].min()
                max_dd_idx = period_data['drawdown'].idxmin()
                recovery_value = drawdown_df.iloc[end_idx]['cumulative_returns']
                
                periods.append({
                    'start_date': drawdown_df.index[start_idx],
                    'end_date': drawdown_df.index[end_idx],
                    'peak_date': drawdown_df.index[start_idx],
                    'trough_date': max_dd_idx,
                    'duration_days': (drawdown_df.index[end_idx] - drawdown_df.index[start_idx]).days,
                    'recovery_days': (drawdown_df.index[end_idx] - max_dd_idx).days,
                    'max_drawdown': max_dd,
                    'max_drawdown_pct': max_dd * 100,
                    'recovery_value': recovery_value
                })
        
        return pd.DataFrame(periods)
    
    def calculate_drawdown_metrics(
        self,
        returns: pd.Series
    ) -> Dict[str, float]:
        """
        Calculate comprehensive drawdown statistics.
        
        Args:
            returns: Return series
        
        Returns:
            Dictionary with drawdown metrics
        """
        dd_df = self.calculate_drawdowns(returns)
        periods_df = self.get_drawdown_periods(dd_df, threshold=-0.01)
        
        # Maximum drawdown
        max_drawdown = dd_df['drawdown'].min()
        max_drawdown_date = dd_df.loc[dd_df['drawdown'].idxmin()].name
        
        # Current drawdown
        current_drawdown = dd_df['drawdown'].iloc[-1]
        
        # Drawdown statistics
        if len(periods_df) > 0:
            avg_drawdown = periods_df['max_drawdown'].mean()
            median_drawdown = periods_df['max_drawdown'].median()
            avg_duration = periods_df['duration_days'].mean()
            avg_recovery = periods_df['recovery_days'].mean()
            worst_duration = periods_df['duration_days'].max()
            worst_recovery = periods_df['recovery_days'].max()
            num_drawdowns = len(periods_df)
            
            # Frequency of drawdowns
            total_days = (dd_df.index[-1] - dd_df.index[0]).days
            avg_days_between = total_days / num_drawdowns if num_drawdowns > 0 else 0
        else:
            avg_drawdown = 0
            median_drawdown = 0
            avg_duration = 0
            avg_recovery = 0
            worst_duration = 0
            worst_recovery = 0
            num_drawdowns = 0
            avg_days_between = 0
        
        # Drawdown percentiles
        if len(periods_df) > 0:
            dd_percentiles = periods_df['max_drawdown'].quantile([0.5, 0.75, 0.9, 0.95, 0.99])
        else:
            dd_percentiles = pd.Series([0, 0, 0, 0, 0])
        
        # Time under water
        time_under_water = (dd_df['drawdown'] < -0.05).sum() / len(dd_df)
        time_under_water_10pct = (dd_df['drawdown'] < -0.10).sum() / len(dd_df)
        
        # Calmar ratio (annual return / max drawdown)
        annual_return = returns.mean() * 252
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown < 0 else 0
        
        return {
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown * 100,
            'max_drawdown_date': max_drawdown_date,
            'current_drawdown': current_drawdown,
            'current_drawdown_pct': current_drawdown * 100,
            'avg_drawdown': avg_drawdown,
            'median_drawdown': median_drawdown,
            'avg_duration_days': avg_duration,
            'avg_recovery_days': avg_recovery,
            'worst_duration_days': worst_duration,
            'worst_recovery_days': worst_recovery,
            'num_drawdowns': num_drawdowns,
            'avg_days_between_drawdowns': avg_days_between,
            'time_under_water_5pct': time_under_water,
            'time_under_water_10pct': time_under_water_10pct,
            'calmar_ratio': calmar_ratio,
            'drawdown_95pct': dd_percentiles.iloc[3] if len(dd_percentiles) > 3 else 0,
            'drawdown_99pct': dd_percentiles.iloc[4] if len(dd_percentiles) > 4 else 0
        }
    
    def conditional_drawdown_at_risk(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
        window: int = 252
    ) -> Dict[str, float]:
        """
        Calculate Conditional Drawdown at Risk (CDaR).
        
        Similar to CVaR but for drawdowns rather than returns.
        
        Args:
            returns: Return series
            confidence: Confidence level
            window: Rolling window for drawdown calculation
        
        Returns:
            Dictionary with CDaR metrics
        """
        # Calculate rolling drawdowns
        cum_returns = (1 + returns).cumprod()
        rolling_peak = cum_returns.rolling(window, min_periods=1).max()
        drawdown = (cum_returns - rolling_peak) / rolling_peak
        
        drawdown_clean = drawdown.dropna()
        
        # VaR of drawdowns
        var_percentile = (1 - confidence) * 100
        drawdown_var = np.percentile(drawdown_clean, var_percentile)
        
        # Conditional Drawdown at Risk (average of worst drawdowns)
        tail_drawdowns = drawdown_clean[drawdown_clean <= drawdown_var]
        cdar = tail_drawdowns.mean() if len(tail_drawdowns) > 0 else drawdown_var
        
        # Average drawdown
        avg_drawdown = drawdown_clean.mean()
        
        return {
            'drawdown_var': drawdown_var,
            'drawdown_var_pct': drawdown_var * 100,
            'conditional_drawdown': cdar,
            'conditional_drawdown_pct': cdar * 100,
            'avg_drawdown': avg_drawdown,
            'confidence': confidence,
            'window': window
        }
    
    def ulcer_index(self, returns: pd.Series) -> float:
        """
        Calculate Ulcer Index (square root of mean squared drawdown).
        
        Measures downside risk, penalizes prolonged drawdowns.
        """
        dd_df = self.calculate_drawdowns(returns)
        drawdowns = dd_df['drawdown']
        
        # Ulcer Index = sqrt(mean(drawdown^2))
        ui = np.sqrt(np.mean(drawdowns**2))
        
        return ui
    
    def pain_index(self, returns: pd.Series) -> float:
        """
        Calculate Pain Index (mean drawdown).
        
        Average depth of drawdowns over time.
        """
        dd_df = self.calculate_drawdowns(returns)
        drawdowns = dd_df['drawdown']
        
        # Pain Index = mean(drawdown)
        pi = -drawdowns.mean()  # Positive number
        
        return pi
    
    def drawdown_duration_at_risk(
        self,
        returns: pd.Series,
        confidence: float = 0.95
    ) -> float:
        """
        Calculate Drawdown Duration at Risk.
        
        The duration that is exceeded with probability (1-confidence).
        """
        periods_df = self.get_drawdown_periods(
            self.calculate_drawdowns(returns),
            threshold=-0.01
        )
        
        if len(periods_df) == 0:
            return 0
        
        durations = periods_df['duration_days']
        
        # Percentile of durations
        duration_var = np.percentile(durations, confidence * 100)
        
        return duration_var
    
    def compare_drawdowns(
        self,
        strategies_dict: Dict[str, pd.Series]
    ) -> pd.DataFrame:
        """
        Compare drawdown metrics across multiple strategies.
        
        Args:
            strategies_dict: Dict of strategy name -> return series
        
        Returns:
            DataFrame with drawdown comparison
        """
        results = []
        
        for name, returns in strategies_dict.items():
            metrics = self.calculate_drawdown_metrics(returns)
            
            # Add CDaR
            cdar = self.conditional_drawdown_at_risk(returns)
            
            # Add Ulcer Index
            ui = self.ulcer_index(returns)
            
            results.append({
                'strategy': name,
                'max_drawdown_pct': metrics['max_drawdown_pct'],
                'avg_drawdown_pct': metrics['avg_drawdown'] * 100,
                'current_drawdown_pct': metrics['current_drawdown_pct'],
                'avg_duration_days': metrics['avg_duration_days'],
                'avg_recovery_days': metrics['avg_recovery_days'],
                'num_drawdowns': metrics['num_drawdowns'],
                'time_under_water_5pct': metrics['time_under_water_5pct'],
                'calmar_ratio': metrics['calmar_ratio'],
                'cdar_95': cdar['conditional_drawdown_pct'],
                'ulcer_index': ui * 100,
                'worst_drawdown_date': metrics['max_drawdown_date']
            })
        
        return pd.DataFrame(results).sort_values('max_drawdown_pct')
    
    def drawdown_limit_monitor(
        self,
        returns: pd.Series,
        max_drawdown_limit: float = -0.20,
        recovery_days_limit: int = 60,
        warning_levels: List[float] = [-0.10, -0.15, -0.18]
    ) -> Dict:
        """
        Monitor drawdown against limits and generate alerts.
        
        Args:
            returns: Return series
            max_drawdown_limit: Hard limit for drawdown
            recovery_days_limit: Maximum days to recover
            warning_levels: Drawdown levels for warnings
        
        Returns:
            Dictionary with drawdown status and alerts
        """
        dd_df = self.calculate_drawdowns(returns)
        current_dd = dd_df['drawdown'].iloc[-1]
        periods_df = self.get_drawdown_periods(dd_df)
        
        alerts = []
        status = 'GREEN'
        
        # Check current drawdown against limits
        if current_dd <= max_drawdown_limit:
            status = 'BLACK'
            alerts.append({
                'severity': 'CRITICAL',
                'message': f"Drawdown limit breached: {current_dd:.2%} vs limit {max_drawdown_limit:.2%}",
                'current_value': current_dd,
                'limit': max_drawdown_limit
            })
        elif current_dd <= warning_levels[2]:
            status = 'RED'
            alerts.append({
                'severity': 'HIGH',
                'message': f"Drawdown at critical level: {current_dd:.2%}",
                'current_value': current_dd
            })
        elif current_dd <= warning_levels[1]:
            status = 'YELLOW'
            alerts.append({
                'severity': 'MEDIUM',
                'message': f"Drawdown at warning level: {current_dd:.2%}",
                'current_value': current_dd
            })
        elif current_dd <= warning_levels[0]:
            status = 'YELLOW'
            alerts.append({
                'severity': 'LOW',
                'message': f"Drawdown approaching: {current_dd:.2%}",
                'current_value': current_dd
            })
        
        # Check recovery time
        if len(periods_df) > 0:
            current_period = periods_df.iloc[-1] if len(periods_df) > 0 else None
            if current_period is not None:
                current_duration = (dd_df.index[-1] - current_period['start_date']).days
                
                if current_duration > recovery_days_limit:
                    alerts.append({
                        'severity': 'HIGH',
                        'message': f"Drawdown duration exceeded limit: {current_duration} days vs {recovery_days_limit} days",
                        'current_value': current_duration,
                        'limit': recovery_days_limit
                    })
                    if status != 'BLACK':
                        status = 'RED'
        
        return {
            'current_drawdown': current_dd,
            'drawdown_pct': current_dd * 100,
            'status': status,
            'alerts': alerts,
            'limit': max_drawdown_limit,
            'recovery_days_limit': recovery_days_limit
        }