"""
Tests for ml_config.py - ESSENTIALS ONLY
"""
import pytest
from ml_pipeline.ml_config import MLConfig


class TestMLConfig:
    """Essential tests for MLConfig."""

    def test_get_feature_columns(self):
        """Test that get_feature_columns returns valid features."""
        features = MLConfig.get_feature_columns()

        assert isinstance(features, list)
        assert len(features) > 20  # Must have enough features
        assert 'living_area' in features
        assert 'neighborhood_avg_price' in features
        assert len(features) == len(set(features))  # No duplicates

    def test_get_model_configs(self):
        """Test that get_model_configs returns valid models."""
        configs = MLConfig.get_model_configs()

        assert isinstance(configs, dict)
        assert len(configs) > 5  # At least several models

        # Verify the structure of each model
        for model_name, config in configs.items():
            assert 'model' in config
            assert 'scale' in config
            assert hasattr(config['model'], 'fit')  # Must be trainable

    def test_paths_exist(self):
        """Test that the critical paths exist."""
        assert MLConfig.get_base_dir().exists()
        assert MLConfig.get_data_dir().exists()
        assert MLConfig.get_ml_results_dir().exists()
