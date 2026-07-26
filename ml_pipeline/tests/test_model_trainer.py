"""
Tests for model_trainer.py - ESSENTIALS ONLY
"""
import pytest
import pandas as pd
from sklearn.linear_model import Ridge
from ml_pipeline.modeling.model_trainer import ModelTrainer


class TestModelTrainer:
    """Essential tests for ModelTrainer."""

    def test_compare_models(self, sample_features_target, temp_output_dir):
        """Test that compare_models runs CV and returns results."""
        X, y = sample_features_target
        trainer = ModelTrainer(output_dir=temp_output_dir)

        # Reduced dataset for speed
        results_df = trainer.compare_models(X.head(50), y.head(50), n_splits=3)

        assert isinstance(results_df, pd.DataFrame)
        assert len(results_df) > 5  # Several models compared
        assert 'model' in results_df.columns
        assert 'r2_val' in results_df.columns
        assert 'r2_train' in results_df.columns
        assert 'overfitting_gap' in results_df.columns

    def test_train_final_model(self, sample_features_target, temp_output_dir):
        """Test that train_final_model trains and can predict."""
        X, y = sample_features_target
        trainer = ModelTrainer(output_dir=temp_output_dir)

        model = Ridge()
        final_model = trainer.train_final_model(model, X, y, scaler=None)

        assert final_model is not None
        predictions = final_model.predict(X)
        assert len(predictions) == len(y)

    def test_save_model(self, sample_features_target, temp_output_dir):
        """Test that the model is saved correctly."""
        import joblib
        X, y = sample_features_target
        trainer = ModelTrainer(output_dir=temp_output_dir)

        model = Ridge()
        final_model = trainer.train_final_model(model, X, y, scaler=None)

        # Save model
        model_path = temp_output_dir / 'test_model.pkl'
        joblib.dump(final_model, model_path)

        # Verify it was saved
        assert model_path.exists()

        # Load and verify it works
        loaded_model = joblib.load(model_path)
        predictions = loaded_model.predict(X)
        assert len(predictions) == len(y)
