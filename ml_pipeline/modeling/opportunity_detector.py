import pandas as pd
import numpy as np


class OpportunityDetector:
    """
    Detects real estate investment opportunities.

    Identifies properties where the actual price is significantly
    lower than the price predicted by the model.

    Args:
        model: Already trained ML model
        threshold: Minimum discount threshold (default: 0.10 = 10%)
        scaler: RobustScaler if the model was trained with scaling
        log_transformed: True if the model predicts in log(price)
    """

    def __init__(self, model, threshold: float = 0.10, scaler=None, log_transformed: bool = False):
        self.model = model
        self.threshold = threshold
        self.scaler = scaler
        self.log_transformed = log_transformed
        self.predictions = None

    def find_opportunities(self, df: pd.DataFrame, features: list):
        """
        Finds undervalued properties.

        Args:
            df: DataFrame with properties (must include 'price')
            features: List of feature names for the model

        Returns:
            pd.DataFrame: Undervalued properties sorted by discount
        """
        # Compute predictions
        X = df[features]
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
            predictions_raw = self.model.predict(X_scaled)
        else:
            predictions_raw = self.model.predict(X)

        # If the model predicts in log, revert to €
        if self.log_transformed:
            self.predictions = np.expm1(predictions_raw)
        else:
            self.predictions = predictions_raw
        result = df.copy()
        result['predicted_price'] = self.predictions
        result['price_difference'] = result['predicted_price'] - result['price']
        result['discount_pct'] = result['price_difference'] / result['predicted_price']

        # Filter only opportunities (discount >= threshold)
        opportunities = result[result['discount_pct'] >= self.threshold].copy()

        # Sort by largest discount
        opportunities = opportunities.sort_values('discount_pct', ascending=False)

        # Compute potential savings
        opportunities['potential_savings'] = opportunities['price_difference']

        return opportunities

    def analyze_by_neighborhood(self, opportunities):
        """
        Analyzes opportunities by neighborhood.

        Args:
            opportunities: DataFrame containing the detected opportunities

        Returns:
            pd.DataFrame: Statistics by neighborhood
        """
        if len(opportunities) == 0:
            return pd.DataFrame()
        
        stats = opportunities.groupby('neighborhood').agg({
            'discount_pct': ['count', 'mean', 'max'],
            'price': 'median',
            'predicted_price': 'median',
            'potential_savings': 'sum'
        }).reset_index()
        
        stats.columns = [
            'neighborhood',
            'num_opportunities',
            'avg_discount_pct',
            'max_discount_pct',
            'median_price',
            'median_predicted',
            'total_savings'
        ]
        
        stats = stats.sort_values('num_opportunities', ascending=False)
        
        return stats
    
    def get_summary(self, opportunities):
        """
        Generates a summary of detected opportunities.

        Args:
            opportunities: DataFrame containing the detected opportunities

        Returns:
            dict: Summary with the main statistics
        """
        if len(opportunities) == 0:
            return {
                'total_opportunities': 0,
                'avg_discount': 0,
                'max_discount': 0,
                'total_savings': 0
            }
        
        return {
            'total_opportunities': len(opportunities),
            'avg_discount': opportunities['discount_pct'].mean(),
            'max_discount': opportunities['discount_pct'].max(),
            'total_savings': opportunities['potential_savings'].sum(),
            'avg_price': opportunities['price'].mean(),
            'avg_predicted': opportunities['predicted_price'].mean()
        }
