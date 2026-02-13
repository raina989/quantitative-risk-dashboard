# backend/app/services/correlation_analyzer.py
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Optional
import warnings

class CorrelationAnalyzer:
    """Strategy correlation and clustering analysis."""
    
    def __init__(self):
        """Initialize correlation analyzer."""
        pass
    
    def calculate_correlation_matrix(
        self,
        returns_df: pd.DataFrame,
        method: str = 'pearson'
    ) -> pd.DataFrame:
        """
        Calculate pairwise correlation matrix for strategies.
        
        Args:
            returns_df: DataFrame with strategies as columns, returns as rows
            method: 'pearson', 'spearman', or 'kendall'
        
        Returns:
            Correlation matrix
        """
        return returns_df.corr(method=method)
    
    def calculate_distance_matrix(
        self,
        correlation_matrix: pd.DataFrame,
        distance_method: str = 'correlation'
    ) -> pd.DataFrame:
        """
        Convert correlation matrix to distance matrix for clustering.
        
        Args:
            correlation_matrix: Correlation matrix
            distance_method: 'correlation' (1 - corr) or 'abs_correlation' (1 - |corr|)
        
        Returns:
            Distance matrix
        """
        if distance_method == 'correlation':
            # 1 - correlation (negative correlations are far)
            distance = 1 - correlation_matrix
        elif distance_method == 'abs_correlation':
            # 1 - |correlation| (sign doesn't matter)
            distance = 1 - abs(correlation_matrix)
        else:
            raise ValueError(f"Unknown distance method: {distance_method}")
        
        # Ensure symmetric and non-negative
        distance = (distance + distance.T) / 2
        distance = distance.clip(lower=0)
        
        return distance
    
    def hierarchical_clustering(
        self,
        returns_df: pd.DataFrame,
        n_clusters: int = 5,
        linkage_method: str = 'ward',
        distance_method: str = 'correlation'
    ) -> Dict:
        """
        Perform hierarchical clustering on strategies.
        
        Args:
            returns_df: DataFrame with strategies as columns
            n_clusters: Number of clusters to form
            linkage_method: 'ward', 'complete', 'average', 'single'
            distance_method: 'correlation' or 'abs_correlation'
        
        Returns:
            Dictionary with clustering results
        """
        # Calculate correlation matrix
        corr_matrix = self.calculate_correlation_matrix(returns_df)
        
        # Convert to distance matrix
        distance_matrix = self.calculate_distance_matrix(corr_matrix, distance_method)
        
        # Convert to condensed distance matrix
        condensed_distances = pdist(distance_matrix.values, metric='euclidean')
        
        # Perform hierarchical clustering
        linkage_matrix = linkage(condensed_distances, method=linkage_method)
        
        # Form clusters
        clusters = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
        
        # Create cluster assignment DataFrame
        cluster_df = pd.DataFrame({
            'strategy': corr_matrix.columns,
            'cluster': clusters
        })
        
        # Calculate cluster means
        cluster_means = corr_matrix.copy()
        cluster_means['cluster'] = clusters
        cluster_profiles = cluster_means.groupby('cluster').mean()
        
        return {
            'linkage_matrix': linkage_matrix,
            'clusters': cluster_df,
            'cluster_profiles': cluster_profiles,
            'correlation_matrix': corr_matrix,
            'distance_matrix': distance_matrix,
            'n_clusters': n_clusters,
            'linkage_method': linkage_method
        }
    
    def kmeans_clustering(
        self,
        returns_df: pd.DataFrame,
        n_clusters: int = 5,
        n_init: int = 10
    ) -> Dict:
        """
        Perform k-means clustering on strategies.
        
        Uses correlation matrix as features for clustering.
        """
        # Calculate correlation matrix
        corr_matrix = self.calculate_correlation_matrix(returns_df)
        
        # Use correlation with all strategies as features
        features = corr_matrix.values
        
        # Standardize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Perform k-means
        kmeans = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=42)
        clusters = kmeans.fit_predict(features_scaled)
        
        # Cluster assignments
        cluster_df = pd.DataFrame({
            'strategy': corr_matrix.columns,
            'cluster': clusters
        })
        
        # Cluster centers
        centers_scaled = kmeans.cluster_centers_
        centers = scaler.inverse_transform(centers_scaled)
        center_df = pd.DataFrame(
            centers,
            columns=corr_matrix.columns
        )
        center_df.index = [f'Cluster {i+1}' for i in range(n_clusters)]
        
        return {
            'clusters': cluster_df,
            'cluster_centers': center_df,
            'kmeans_model': kmeans,
            'scaler': scaler,
            'n_clusters': n_clusters
        }
    
    def rolling_correlation(
        self,
        returns_df: pd.DataFrame,
        strategy1: str,
        strategy2: str,
        window: int = 60
    ) -> pd.DataFrame:
        """
        Calculate rolling correlation between two strategies.
        
        Args:
            returns_df: DataFrame with returns
            strategy1: Name of first strategy
            strategy2: Name of second strategy
            window: Rolling window size
        
        Returns:
            DataFrame with rolling correlation
        """
        if strategy1 not in returns_df.columns or strategy2 not in returns_df.columns:
            raise ValueError("Strategy not found in returns DataFrame")
        
        rolling_corr = returns_df[strategy1].rolling(window).corr(returns_df[strategy2])
        
        # Calculate stability metrics
        mean_corr = rolling_corr.mean()
        std_corr = rolling_corr.std()
        min_corr = rolling_corr.min()
        max_corr = rolling_corr.max()
        
        result = pd.DataFrame({
            'rolling_correlation': rolling_corr,
            'strategy1': strategy1,
            'strategy2': strategy2
        })
        
        return result, {
            'mean': mean_corr,
            'std': std_corr,
            'min': min_corr,
            'max': max_corr,
            'volatility_of_correlation': std_corr
        }
    
    def find_diversifying_strategies(
        self,
        returns_df: pd.DataFrame,
        benchmark: str,
        threshold: float = 0.5
    ) -> pd.DataFrame:
        """
        Find strategies with low correlation to benchmark.
        
        Args:
            returns_df: DataFrame with strategies
            benchmark: Name of benchmark strategy
            threshold: Maximum correlation threshold
        
        Returns:
            DataFrame with low-correlation strategies
        """
        if benchmark not in returns_df.columns:
            raise ValueError(f"Benchmark {benchmark} not found")
        
        correlations = returns_df.corrwith(returns_df[benchmark])
        
        # Filter strategies with correlation below threshold
        low_corr = correlations[abs(correlations) < threshold].drop(benchmark)
        
        result = pd.DataFrame({
            'strategy': low_corr.index,
            'correlation_with_benchmark': low_corr.values,
            'abs_correlation': abs(low_corr.values)
        }).sort_values('abs_correlation')
        
        return result
    
    def correlation_breakdown_alert(
        self,
        returns_df: pd.DataFrame,
        historical_correlations: pd.DataFrame,
        strategy_pairs: List[Tuple[str, str]],
        z_score_threshold: float = 3.0,
        window: int = 20
    ) -> pd.DataFrame:
        """
        Detect correlation breakdowns (correlations significantly different from historical).
        
        Args:
            returns_df: Current returns data
            historical_correlations: Historical correlation matrix
            strategy_pairs: List of strategy pairs to monitor
            z_score_threshold: Z-score threshold for alert
            window: Window for recent correlation
        
        Returns:
            DataFrame with correlation breakdown alerts
        """
        alerts = []
        
        for s1, s2 in strategy_pairs:
            if s1 not in returns_df.columns or s2 not in returns_df.columns:
                continue
            
            # Recent correlation (last window days)
            recent_corr = returns_df[s1].rolling(window).corr(returns_df[s2]).iloc[-1]
            
            # Historical correlation (full history)
            hist_corr = historical_correlations.loc[s1, s2] if s1 in historical_correlations.index else 0
            
            # Z-score of deviation
            corr_diff = recent_corr - hist_corr
            
            # Estimate volatility of correlation
            rolling_corr = returns_df[s1].rolling(window).corr(returns_df[s2])
            corr_vol = rolling_corr.std()
            
            if corr_vol > 0:
                z_score = abs(corr_diff) / corr_vol
                
                if z_score > z_score_threshold:
                    alerts.append({
                        'strategy1': s1,
                        'strategy2': s2,
                        'recent_correlation': recent_corr,
                        'historical_correlation': hist_corr,
                        'difference': corr_diff,
                        'z_score': z_score,
                        'alert_level': 'HIGH' if z_score > 4 else 'MEDIUM'
                    })
        
        return pd.DataFrame(alerts)
    
    def optimal_cluster_count(
        self,
        returns_df: pd.DataFrame,
        max_clusters: int = 10,
        method: str = 'silhouette'
    ) -> Dict:
        """
        Determine optimal number of clusters using various metrics.
        
        Args:
            returns_df: DataFrame with strategies
            max_clusters: Maximum number of clusters to test
            method: 'silhouette', 'elbow', or 'gap'
        
        Returns:
            Dictionary with optimal cluster count
        """
        corr_matrix = self.calculate_correlation_matrix(returns_df)
        features = corr_matrix.values
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        results = []
        
        for n in range(2, min(max_clusters + 1, len(returns_df.columns))):
            kmeans = KMeans(n_clusters=n, n_init=10, random_state=42)
            labels = kmeans.fit_predict(features_scaled)
            
            # Silhouette score
            if method == 'silhouette':
                from sklearn.metrics import silhouette_score
                if len(set(labels)) > 1:
                    score = silhouette_score(features_scaled, labels)
                else:
                    score = 0
                
                results.append({'n_clusters': n, 'silhouette_score': score})
            
            # Inertia (elbow method)
            elif method == 'elbow':
                results.append({'n_clusters': n, 'inertia': kmeans.inertia_})
        
        df_results = pd.DataFrame(results)
        
        # Find optimal (max silhouette, elbow of inertia)
        if method == 'silhouette' and not df_results.empty:
            optimal = df_results.loc[df_results['silhouette_score'].idxmax()]
        elif method == 'elbow' and not df_results.empty:
            # Simple elbow detection
            inertias = df_results['inertia'].values
            diffs = np.diff(inertias)
            elbow_idx = np.argmin(diffs) + 1
            optimal = df_results.iloc[min(elbow_idx, len(df_results)-1)]
        else:
            optimal = {'n_clusters': 3}  # Default
        
        return {
            'optimal_clusters': int(optimal['n_clusters']),
            'analysis_df': df_results,
            'method': method
        }