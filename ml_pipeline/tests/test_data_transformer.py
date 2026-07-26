"""
Tests for data_transformer.py - ESSENTIALS ONLY
"""
import pytest
import pandas as pd
from ml_pipeline.data_preparation.data_transformer import DataTransformer


class TestDataTransformer:
    """Essential tests for DataTransformer."""

    def test_transform_pipeline_completo(self, sample_raw_data):
        """Test of the full transformation pipeline."""
        transformer = DataTransformer(sample_raw_data)
        df_transformed = transformer.transform()

        # Essential checks
        assert isinstance(df_transformed, pd.DataFrame)
        assert len(df_transformed) > 0

        # Critical columns preserved
        assert 'price' in df_transformed.columns
        assert 'living_area' in df_transformed.columns

        # Derived features created
        ratio_cols = [col for col in df_transformed.columns if 'ratio' in col or 'area' in col.lower()]
        assert len(ratio_cols) > 0

        # Correct data types
        assert pd.api.types.is_numeric_dtype(df_transformed['price'])

        # No duplicates if there is a url column
        if 'url' in df_transformed.columns:
            assert len(df_transformed) == len(df_transformed['url'].unique())
