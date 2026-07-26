import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import django
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from ml_pipeline.data_preparation.data_transformer import DataTransformer
from ml_pipeline.modeling.model_trainer import ModelTrainer
from ml_pipeline.modeling.opportunity_detector import OpportunityDetector
from ml_pipeline.ml_config import MLConfig, MLDatabaseUploader


def run_pipeline(source='postgresql', save_results=False):
    """
    Runs the full ML pipeline.

    Opportunity detection strategy:
        - Training: INACTIVE properties (sold/withdrawn).
          The model learns the real market price without the risk of
          memorizing properties that are still for sale.
        - Detection: ACTIVE properties (currently for sale).
          The model predicts their fair market value; if the listed
          price is significantly lower → investment opportunity.

    Args:
        source: 'postgresql' or 'csv'
        save_results: Whether to save local files (CSVs, models).

    Returns:
        dict: Full results
    """

    print("ML PIPELINE - AMSTERDAM PRICE PREDICTION")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 1: LOAD DATA
    print("\n[1/9] Data loading")

    if source == 'postgresql':
        # Load from Django ORM
        try:
            os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
            django.setup()
            
            from properties.models import Property
            
            properties = Property.objects.filter(price__gt=0)
            
            # Conversion
            numeric_fields = ['price', 'living_area', 'latitude', 'longitude',
                            'rooms', 'bedrooms', 'bathrooms', 'year_built', 'floor']
            df_raw = MLConfig.django_to_pandas(properties, numeric_fields)

            print(f"- Loaded {len(df_raw)} properties from PostgreSQL")

        except Exception as e:
            print(f"ERROR: Error loading from PostgreSQL: {e}")
            raise

    else:
        # Load from CSV
        csv_path = MLConfig.get_csv_path()
        df_raw = pd.read_csv(csv_path)
        print(f"- Loaded {len(df_raw)} properties from CSV")

    # 2: TRANSFORMATION (Cleaning + Feature Engineering)
    print("\n[2/9] Data transformation")

    transformer = DataTransformer(df_raw)
    df_transformed = transformer.transform()

    # Split active / inactive:
    # Inactive (historical) properties for training
    df_train  = df_transformed[df_transformed['is_active'] == False].copy()
    # Active (for sale) properties for opportunity detection
    df_detect = df_transformed[df_transformed['is_active'] == True].copy()

    print(f"\n- Properties for training (inactive): {len(df_train)}")
    print(f"- Properties for detection (active):  {len(df_detect)}")

    if len(df_detect) == 0:
        raise ValueError("ERROR: No active properties to detect opportunities.")

    # 3: PREPARE FEATURES AND TARGET
    print("\n[3/9] Preparation for modeling")

    features = MLConfig.get_feature_columns()
    target = 'price'

    # Validate features
    for df, name in [(df_train, 'training'), (df_detect, 'active')]:
        missing = [f for f in features if f not in df.columns]
        if missing:
            raise ValueError(f"ERROR: Missing features in {name} ({len(missing)}): {missing}")

    # X and y from inactive properties only (training)
    X = df_train[features]
    y = df_train[target]

    # Log-transform of the target
    if MLConfig.LOG_TRANSFORM_TARGET:
        y_train_target = np.log1p(y)
        inverse_transform = np.expm1
        print(f"- Logarithmic form of the target (price)")
    else:
        y_train_target = y
        inverse_transform = lambda v: v

    print(f"- Available features: {len(features)}")
    print(f"- Training samples: {len(X)}")

    # 4: COMPARE MODELS
    print("\n[4/9] Model comparison")
    
    trainer = ModelTrainer()
    comparison_df = trainer.compare_models(
        X, y_train_target, 
        n_splits=5, 
        y_original=y, 
        inverse_transform=inverse_transform
    )
    
    # 5: TUNE HYPERPARAMETERS AND SELECT BEST
    print("\n[5/9] Hyperparameter tuning")

    final_model_name, best_metrics, tuned_results, linear_scaler, LINEAR_MODELS = trainer.tune_and_select_best(
        X, y_train_target, y, inverse_transform, comparison_df
    )
    
    for col in ['r2_test', 'rmse_test', 'mae_test', 'mape_test']:
        if col not in comparison_df.columns:
            comparison_df[col] = np.nan

    # Update comparison_df with post-tuning results
    for model_name, metrics in tuned_results.items():
        mask = comparison_df['model'] == model_name
        # For tuned models: overwrite CV with the post-tuning results
        if 'cv_val_r2_eur' in metrics:
            comparison_df.loc[mask, 'r2_val'] = metrics['cv_val_r2_eur']
            comparison_df.loc[mask, 'r2_val_std'] = metrics['cv_val_r2_std']
            comparison_df.loc[mask, 'rmse_val'] = metrics['cv_val_rmse_eur']
            comparison_df.loc[mask, 'mae_val'] = metrics['cv_val_mae_eur']
            comparison_df.loc[mask, 'r2_train'] = metrics['cv_train_r2_eur']
            comparison_df.loc[mask, 'overfitting_gap'] = metrics['cv_overfitting_gap']
        # For all models: write R²_test (holdout, 20%)
        if 'test_r2_eur' in metrics and metrics['test_r2_eur'] is not None:
            comparison_df.loc[mask, 'r2_test'] = metrics['test_r2_eur']
            comparison_df.loc[mask, 'rmse_test'] = metrics.get('test_rmse_eur')
            comparison_df.loc[mask, 'mae_test'] = metrics.get('test_mae_eur')
            comparison_df.loc[mask, 'mape_test'] = metrics.get('test_mape_eur')

    final_comparison_df = comparison_df.sort_values('r2_val', ascending=False).reset_index(drop=True)

    # 6: TRAIN FINAL MODEL
    print("\n[6/9] Final training")

    final_model = best_metrics['model']
    scaler = linear_scaler if final_model_name in LINEAR_MODELS else None

    # Train on all inactive data to have complete information
    # Pass the tuning scaler to avoid data leakage
    final_model = trainer.train_final_model(final_model, X, y_train_target, scaler=scaler)

    # Update trainer
    trainer.best_model_name = final_model_name
    trainer.best_model = final_model
    trainer.best_r2 = best_metrics['cv_val_r2_eur']

    # 7: DETECT OPPORTUNITIES
    # Predictions on active properties
    print("\n[7/9] Opportunity detection")

    detector = OpportunityDetector(
        model=final_model,
        threshold=MLConfig.OPPORTUNITY_DISCOUNT_THRESHOLD,
        scaler=trainer.scaler,
        log_transformed=MLConfig.LOG_TRANSFORM_TARGET,
    )

    opportunities = detector.find_opportunities(df_detect, features)
    
    summary = detector.get_summary(opportunities)
    
    print(f"- Opportunities detected: {summary['total_opportunities']}")
    print(f"- Average discount: {summary['avg_discount']*100:.1f}%")
    print(f"- Maximum discount: {summary['max_discount']*100:.1f}%")
    print(f"- Total potential savings: €{summary['total_savings']:,.0f}")

    # Analysis by neighborhood
    neighborhood_analysis = detector.analyze_by_neighborhood(opportunities)

    # 8: SAVE RESULTS
    if save_results:
        print("\n[8/9] Saving results")

        trainer.save_results('model_comparison.csv', df=final_comparison_df)  # Final results (post-tuning)
        trainer.save_results('opportunities.csv', df=opportunities)
        trainer.save_results('opportunities_by_neighborhood.csv', df=neighborhood_analysis)
        trainer.save_model('best_model.pkl')
        trainer.export_feature_importance('feature_importance.json')

        print(f"\nALL results saved to: {trainer.output_dir}/")
    else:
        print("\n[8/9] Results NOT saved (save_results=False)")

    # 9: UPDATE DATABASE (PostgreSQL)
    predictions_count = 0
    if source == 'postgresql':
        print("\n[9/9] Updating PostgreSQL database")

        try:
            # Get the full row with ALL metrics from comparison_df
            best_row = final_comparison_df[final_comparison_df['model'] == final_model_name].iloc[0]
            
            metrics = {
                'r2_val': best_metrics['cv_val_r2_eur'],
                'rmse_val': best_metrics['cv_val_rmse_eur'],
                'mae_val': best_metrics['cv_val_mae_eur'],
                'mape_val': best_metrics.get('cv_val_mape'),
                'medae_val': best_metrics.get('cv_val_medae'),
                'me_val': best_metrics.get('cv_val_me'),
                'mpe_val': best_metrics.get('cv_val_mpe'),
                'r2_val_std': best_metrics.get('cv_val_r2_std'),
                'rmse_val_std': best_metrics.get('cv_val_rmse_std'),
                'mae_val_std': best_metrics.get('cv_val_mae_std'),
                'r2_train': best_metrics.get('cv_train_r2_eur'),
                'rmse_train': best_metrics.get('cv_train_rmse_eur'),
                'mae_train': best_metrics.get('cv_train_mae_eur'),
                'r2_test': best_metrics.get('test_r2_eur'),
                'rmse_test': best_metrics.get('test_rmse_eur'),
                'mae_test': best_metrics.get('test_mae_eur'),
                'mape_test': best_metrics.get('test_mape_eur'),
                'overfitting_gap': best_metrics.get('cv_overfitting_gap'),
                'training_time': best_row.get('training_time'),
                'n_samples': len(X),
                'n_features': len(features),
            }

            # Sanitize hyperparameters: NaN -> None (valid in JSON)
            clean_params = {
                k: None if (isinstance(v, float) and np.isnan(v)) else v
                for k, v in trainer.best_model.get_params().items()
            }
            
            uploader = MLDatabaseUploader(
                model_name=trainer.best_model_name,
                metrics=metrics,
                hyperparameters=clean_params,
                model_category=best_row['category']
            )

            # 1. Save model to DB
            ml_model = uploader.upload_model()

            # 2. Save predictions on ACTIVE properties computed in OpportunityDetector
            predictions_count = uploader.upload_predictions(
                df_transformed=df_detect,
                predictions=detector.predictions,
                ml_model_obj=ml_model,
            )

            print(f"DB update completed")

        except Exception as e:
            print(f"ERROR: Could not update the database: {e}")
            print(f"Results have been saved to CSV")

    # END OF PIPELINE
    print("\nML PIPELINE COMPLETED")
    print(f"- Best model: {trainer.best_model_name}")
    print(f"- R2 Score: {trainer.best_r2:.4f}")
    print(f"- Trained with: {len(df_train)} inactive properties")
    print(f"- Evaluated on: {len(df_detect)} active properties")
    print(f"- Opportunities: {summary['total_opportunities']}")
    print(f"- Results: {MLConfig.get_ml_results_dir()}/")
    if source == 'postgresql':
        print(f"- DB updated: {predictions_count} predictions")
    
    return {
        'model': final_model,
        'model_name': trainer.best_model_name,
        'comparison': final_comparison_df,
        'opportunities': opportunities,
        'summary': summary,
        'db_updated': predictions_count
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ML Pipeline')
    parser.add_argument('--source', default='postgresql', choices=['postgresql', 'csv'])
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()
    
    results = run_pipeline(
        source=args.source,
        save_results=not args.no_save
    )
