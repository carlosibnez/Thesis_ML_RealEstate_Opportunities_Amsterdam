"""
Tests for opportunity_detector.py - ESSENTIALS ONLY
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock
from ml_pipeline.modeling.opportunity_detector import OpportunityDetector


class TestOpportunityDetector:
    """Essential tests for OpportunityDetector."""

    def test_find_opportunities_funcionamiento_basico(self):
        """Test of the basic operation of opportunity detection."""
        # Data with clear opportunities
        df = pd.DataFrame({
            'id': [1, 2],
            'price': [400000, 500000],
            'living_area': [80, 90],
            'rooms': [3, 4]
        })

        # Mock that predicts 20% higher = opportunities
        mock_model = Mock()
        mock_model.predict = Mock(return_value=np.array([500000, 600000]))
        
        detector = OpportunityDetector(
            model=mock_model,
            threshold=0.15,
            scaler=None,
            log_transformed=False
        )
        
        opportunities = detector.find_opportunities(df, ['living_area', 'rooms'])
        
        assert isinstance(opportunities, pd.DataFrame)
        assert len(opportunities) == 2
        assert 'discount_pct' in opportunities.columns
        assert all(opportunities['discount_pct'] >= 0.15)
