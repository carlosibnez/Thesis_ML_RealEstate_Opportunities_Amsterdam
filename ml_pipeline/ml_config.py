import os
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    StackingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Load environment variables from .env
load_dotenv()


class MLConfig:
    """Centralized configuration for the ML pipeline"""

    # GENERAL CONFIGURATION

    # Seed
    RANDOM_STATE = 42

    # Reference year for calculations
    CURRENT_YEAR = 2026

    # PREPROCESSING CONFIGURATION
    # Scaler for linear models
    SCALER_CLASS = RobustScaler

    # HYPERPARAMETER TUNING CONFIGURATION
    # Number of iterations for RandomizedSearchCV
    N_ITER_TUNING = 100

    # Dam Square coordinates (center of Amsterdam)
    DAM_SQUARE_LAT = 52.3730
    DAM_SQUARE_LON = 4.8924

    # DATA CLEANING CONFIGURATION
    # Threshold for outlier detection with IQR (configurable from .env)
    IQR_THRESHOLD = float(os.getenv('IQR_THRESHOLD', '1.5'))

    # Discount threshold to identify opportunities (configurable from .env)
    OPPORTUNITY_DISCOUNT_THRESHOLD = float(os.getenv('OPPORTUNITY_THRESHOLD', '0.10'))

    # Log-transform of the target (price): accepts 1/true/yes to enable (configurable from .env)
    LOG_TRANSFORM_TARGET = os.getenv('LOG_TRANSFORM_TARGET', '0').strip().lower() in ('1', 'true', 'yes')


    # FEATURES

    # Energy label mapping
    ENERGY_LABEL_MAPPING = {
        'A++': 7,
        'A+':6,
        'A': 5,
        'B': 4,
        'C': 3,
        'D': 2,
        'E': 1,
        'F': 0,
        'G': 0
    }
    
    # Basic features
    BASIC_FEATURES = [
        'living_area',
        'rooms',
        'bedrooms',
        'bathrooms',
        'floor',
        'year_built',
        'property_type_house',
        'property_type_studio',
        'property_type_room',
        'energy_label_encoded',
    ]
    
    # Amenity features
    AMENITY_FEATURES = [
        'has_balcony',
        'has_garden',
        'is_furnished',
        'has_parking',
    ]

    # Ratio features
    RATIO_FEATURES = [
        'bedroom_ratio',           # bedrooms / rooms
        'bathroom_ratio',          # bathrooms / rooms
        'area_per_room',           # living_area / rooms
        'area_per_bedroom'         # living_area / bedrooms
    ]

    # Geospatial features
    GEOSPATIAL_FEATURES = [
        'distance_to_center_km',   # Distance in km to Dam Square
        'is_central'               # 1 if < 2km from the center
    ]

    # Neighborhood features (aggregated statistics from an official source)
    NEIGHBORHOOD_FEATURES = [
        'neighborhood_avg_area',    # Average area of the neighborhood (WOZ dataset, m²)
        'neighborhood_avg_price',   # Average WOZ-waarde of the neighborhood (€)
        'neighborhood_property_count'  # Housing stock of the neighborhood
    ]

    # Official neighborhood statistics (WOZ gemeente Amsterdam 2025)
    # Loaded from the Django backend (NeighborhoodStats model) when Django is
    # available. Otherwise, the CSV is used.
    NEIGHBORHOOD_STATS: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def _load_neighborhood_stats(cls) -> None:
        """Loads neighborhood statistics from Django ORM or CSV."""
        try:
            from django.apps import apps
            if apps.ready:
                from properties.models import NeighborhoodStats
                qs = NeighborhoodStats.objects.all()
                if qs.exists():
                    for row in qs:
                        cls.NEIGHBORHOOD_STATS[row.neighborhood] = {
                            'woz_value':     row.woz_value,
                            'housing_stock': row.housing_stock,
                            'avg_area_m2':   row.avg_area_m2,
                        }
                    return
        except Exception:
            pass

        # Fallback: CSV
        csv_path = Path(__file__).parent.parent / 'data' / 'amsterdam_neighborhood_stats.csv'
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                cls.NEIGHBORHOOD_STATS[row['neighborhood']] = {
                    'woz_value':      int(row['woz_value']),
                    'housing_stock':  int(row['housing_stock']),
                    'avg_area_m2':    float(row['avg_area_m2']),
                }
            return
        
        raise RuntimeError(
            "ERROR: Could not load NeighborhoodStats. "
            "Verify that the data is in Django ORM or that the CSV exists."
        )

    @classmethod
    def get_feature_columns(cls) -> List[str]:
        """
        Gets the full list of features for the model.

        Features included (23 total):
        - Basic (10): living_area, rooms, bedrooms, bathrooms, floor, year_built,
                       property_type_* (3), energy_label_encoded
        - Amenities (4): has_balcony, has_garden, is_furnished, has_parking
        - Ratios (4): bedroom_ratio, bathroom_ratio, area_per_room, area_per_bedroom
        - Geospatial (2): distance_to_center_km, is_central
        - Neighborhood (3): neighborhood_avg_area, neighborhood_avg_price, neighborhood_property_count

        Returns:
            List[str]: List with the names of the 23 features
        """
        features = []
        features.extend(cls.BASIC_FEATURES)
        features.extend(cls.AMENITY_FEATURES)
        features.extend(cls.RATIO_FEATURES)
        features.extend(cls.GEOSPATIAL_FEATURES)
        features.extend(cls.NEIGHBORHOOD_FEATURES)

        return features
    
    
    # MODEL CONFIGURATION

    @staticmethod
    def get_model_configs() -> Dict[str, Dict[str, Any]]:
        """
        Configuration of all models to compare.

        Model "groups" included:
        - Baselines (DummyRegressor mean / median): Quantify how much
            each real model adds over "predicting the dummy mean".
        - Linear: Linear, Ridge (L2), Lasso (L1), ElasticNet (mixed).
        - Single tree: Decision_Tree.
        - Bagging ensembles: Random_Forest, Extra_Trees.
        - Boosting: Gradient_Boosting, XGBoost, LightGBM.
        - Stacking: combines RF + XGBoost + LightGBM with a meta-Ridge.
        """

        RS = MLConfig.RANDOM_STATE
        
        linear_defaults = {'scale': True, 'category': 'Linear'}
        tree_defaults = {'scale': False, 'category': 'Tree'}
        ensemble_defaults = {'scale': False, 'category': 'Ensemble'}
        boosting_defaults = {'scale': False, 'category': 'Boosting'}
        baseline_defaults = {'scale': False, 'category': 'Baseline'}
        stacking_defaults = {'scale': False, 'category': 'Stacking'}

        # Base learners of the Stacking
        rf_for_stack = RandomForestRegressor(
            n_estimators=200, max_depth=10,
            min_samples_split=20, min_samples_leaf=8,
            max_features=0.8, n_jobs=-1, random_state=RS,
        )
        xgb_for_stack = XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=RS, n_jobs=-1,
        )
        lgbm_for_stack = LGBMRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=RS, n_jobs=-1, verbose=-1,
        )

        return {
            # BASELINES NAIVE
            'Baseline_Mean': {
                **baseline_defaults,
                'model': DummyRegressor(strategy='mean'),
            },
            'Baseline_Median': {
                **baseline_defaults,
                'model': DummyRegressor(strategy='median'),
            },

            # LINEAR MODELS
            'Linear_Regression': {
                **linear_defaults,
                'model': LinearRegression(),
            },
            'Ridge': {
                **linear_defaults,
                'model': Ridge(alpha=10.0, random_state=RS),
            },
            'Lasso': {
                **linear_defaults,
                'model': Lasso(alpha=0.1, random_state=RS, max_iter=10000),
            },
            'ElasticNet': {
                **linear_defaults,
                'model': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=RS, max_iter=10000),
            },

            # SINGLE TREE
            'Decision_Tree': {
                **tree_defaults,
                'model': DecisionTreeRegressor(
                    max_depth=8,
                    min_samples_split=20,
                    min_samples_leaf=8,
                    random_state=RS,
                ),
            },

            # BAGGING ENSEMBLES
            'Random_Forest': {
                **ensemble_defaults,
                'model': RandomForestRegressor(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_split=20,
                    min_samples_leaf=8,
                    max_features=0.8,
                    n_jobs=-1,
                    random_state=RS,
                ),
            },
            'Extra_Trees': {
                **ensemble_defaults,
                'model': ExtraTreesRegressor(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_split=20,
                    min_samples_leaf=8,
                    n_jobs=-1,
                    random_state=RS,
                ),
            },

            # BOOSTING
            'Gradient_Boosting': {
                **boosting_defaults,
                'model': GradientBoostingRegressor(
                    n_estimators=300,
                    max_depth=5,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    learning_rate=0.05,
                    subsample=0.8,
                    max_features=0.8,
                    n_iter_no_change=15,
                    tol=1e-4,
                    random_state=RS,
                ),
            },
            'XGBoost': {
                **boosting_defaults,
                'model': XGBRegressor(
                    n_estimators=500,
                    max_depth=6,
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    early_stopping_rounds=20,
                    eval_metric='rmse',
                    random_state=RS,
                    n_jobs=-1,
                ),
            },
            'LightGBM': {
                **boosting_defaults,
                'model': LGBMRegressor(
                    n_estimators=500,
                    max_depth=6,
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    early_stopping_rounds=20,
                    random_state=RS,
                    n_jobs=-1,
                    verbose=-1,
                ),
            },

            # STACKING ENSEMBLE
            # Combines Random Forest + XGBoost + LightGBM with a meta-Ridge.
            # Internal CV = 5 folds.
            'Stacking': {
                **stacking_defaults,
                'model': StackingRegressor(
                    estimators=[
                        ('rf', rf_for_stack),
                        ('xgb', xgb_for_stack),
                        ('lgbm', lgbm_for_stack),
                    ],
                    final_estimator=Ridge(alpha=1.0, random_state=RS),
                    cv=5,
                    n_jobs=-1,
                ),
            },
        }
    
    
    # PATHS (configurable from .env)

    @staticmethod
    def get_base_dir():
        """Gets the base directory of the project."""
        return Path(__file__).parent.parent

    @staticmethod
    def get_data_dir():
        """
        Data directory.
        Configurable with ML_DATA_DIR in .env
        """
        base = MLConfig.get_base_dir()
        path = Path(os.getenv('ML_DATA_DIR', base / 'data'))
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def get_csv_path():
        """
        Path to the properties CSV.
        Configurable with ML_CSV_PATH in .env
        """
        return Path(os.getenv('ML_CSV_PATH', MLConfig.get_data_dir() / 'properties.csv'))

    @staticmethod
    def get_ml_results_dir():
        """
        Directory for ML results.
        Configurable with ML_OUTPUT_DIR in .env
        """
        base = MLConfig.get_base_dir()
        path = Path(os.getenv('ML_OUTPUT_DIR', base / 'data' / 'ml_results'))
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def get_models_dir():
        """
        Directory for saved models.
        Configurable with ML_MODELS_DIR in .env
        """
        path = Path(os.getenv('ML_MODELS_DIR', MLConfig.get_ml_results_dir() / 'models'))
        path.mkdir(parents=True, exist_ok=True)
        return path


    @staticmethod
    def django_to_pandas(queryset, numeric_fields: List[str]) -> pd.DataFrame:
        """
        Centralized Django QuerySet -> Pandas DataFrame conversion.

        Converts Decimal to float.

        Args:
            queryset: Django QuerySet
            numeric_fields: List of numeric fields to convert

        Returns:
            DataFrame with conversions applied
        """
        # Convert to DataFrame
        data = list(queryset.values())
        df = pd.DataFrame(data)

        # Convert numeric fields
        for field in numeric_fields:
            if field in df.columns:
                df[field] = pd.to_numeric(df[field], errors='coerce')

        return df

    @staticmethod
    def pandas_to_django_decimal(series: pd.Series, decimal_places: int = 2) -> List[Decimal]:
        """Converts a Pandas Series to a list of Decimal."""
        return [
            None if pd.isna(val) else Decimal(str(round(val, decimal_places)))
            for val in series
        ]


class MLDatabaseUploader:
    """
    Upload of ML results to the Django backend.

    Handles:
    - Model versioning
    - Bulk update of predictions
    - Atomic transactions
    """

    def __init__(self, model_name: str, metrics: Dict[str, float],
                 hyperparameters: Dict[str, Any], model_category: str = 'ensemble'):
        """
        Args:
            model_name: Model name (e.g.: 'LightGBM')
            metrics: Dict with {'r2': 0.89, 'rmse': 45000, 'mae': 30000}
            hyperparameters: Model parameters
            model_category: 'linear', 'tree', 'ensemble', 'boosting'
        """
        self.model_name = model_name
        self.metrics = metrics
        self.hyperparameters = hyperparameters
        self.model_category = model_category
        
    def upload_model(self) -> Any:
        """
        Saves MLModel to DB with versioning.

        Returns:
            Created MLModel object
        """
        from properties.models import MLModel

        # Map model name to model type for DB
        model_type_map = {
            'Linear_Regression': 'linear',
            'Ridge': 'linear',
            'Lasso': 'linear',
            'ElasticNet': 'linear',
            'Decision_Tree': 'decision_tree',
            'Random_Forest': 'random_forest',
            'Extra_Trees': 'extra_trees',
            'Gradient_Boosting': 'gradient_boosting',
            'XGBoost': 'xgboost',
            'LightGBM': 'lightgbm',
            'Stacking': 'stacking',
            'Baseline_Mean': 'baseline',
            'Baseline_Median': 'baseline',
        }
        
        model_type = model_type_map.get(self.model_name, 'random_forest')
        version = f"v_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        print(f"Saving model to DB")

        # Deactivate previous models
        MLModel.objects.filter(is_active=True).update(is_active=False)

        # Create new model with ALL metrics
        ml_model = MLModel.objects.create(
            name=self.model_name,
            model_type=model_type,
            version=version,
            r2_val=float(self.metrics.get('r2_val', self.metrics.get('r2', 0))),
            rmse_val=float(self.metrics.get('rmse_val', self.metrics.get('rmse', 0))),
            mae_val=float(self.metrics.get('mae_val', self.metrics.get('mae', 0))),
            mape_val=self.metrics.get('mape_val', self.metrics.get('mape')),
            medae_val=self.metrics.get('medae_val', self.metrics.get('medae')),
            me_val=self.metrics.get('me_val', self.metrics.get('me')),
            mpe_val=self.metrics.get('mpe_val', self.metrics.get('mpe')),
            r2_val_std=self.metrics.get('r2_val_std', self.metrics.get('r2_std')),
            rmse_val_std=self.metrics.get('rmse_val_std', self.metrics.get('rmse_std')),
            mae_val_std=self.metrics.get('mae_val_std', self.metrics.get('mae_std')),
            r2_train=self.metrics.get('r2_train', self.metrics.get('train_r2')),
            rmse_train=self.metrics.get('rmse_train', self.metrics.get('train_rmse')),
            mae_train=self.metrics.get('mae_train', self.metrics.get('train_mae')),
            r2_test=self.metrics.get('r2_test'),
            rmse_test=self.metrics.get('rmse_test'),
            mae_test=self.metrics.get('mae_test'),
            mape_test=self.metrics.get('mape_test'),
            overfitting_gap=self.metrics.get('overfitting_gap'),
            training_time=self.metrics.get('training_time'),
            n_samples=self.metrics.get('n_samples'),
            n_features=self.metrics.get('n_features'),
            hyperparameters=self.hyperparameters,
            is_active=True
        )
        
        print(f"Model saved: {ml_model.name} {ml_model.version}")

        return ml_model

    def upload_predictions(self, df_transformed: pd.DataFrame, predictions: np.ndarray,
                          ml_model_obj: Any) -> int:
        """
        Updates predictions in DB using bulk operations.
        ONLY updates ACTIVE properties.

        Args:
            df_transformed: DataFrame with transformed data
            predictions: Predictions already computed in € (numpy array)
            ml_model_obj: MLModel object from DB

        Returns:
            int: Number of properties updated
        """
        from properties.models import Property, Prediction
        from django.db import transaction

        print(f"Updating predictions for active properties")

        # Validate and convert predictions
        valid_mask = (
            (predictions > 0) & 
            ~np.isnan(predictions) &
            df_transformed['id'].notna()
        )
        
        valid_ids = df_transformed.loc[valid_mask, 'id'].astype(int).tolist()
        valid_predictions = predictions[valid_mask]
        
        if not valid_ids:
            print("ERROR: No valid predictions to update")
            return 0

        # Convert to Decimal
        valid_prices = MLConfig.pandas_to_django_decimal(pd.Series(valid_predictions))

        # Filter only ACTIVE properties to update
        active_ids = set(Property.objects.filter(
            id__in=valid_ids,
            is_active=True
        ).values_list('id', flat=True))

        if not active_ids:
            print("No active properties to update")
            return 0

        # Filter data only for active properties
        active_ids_list = [id for id in valid_ids if id in active_ids]
        active_prices = [price for id, price in zip(valid_ids, valid_prices) if id in active_ids]

        print(f"Updating {len(active_ids_list)} active properties with bulk operations")

        with transaction.atomic():
            # 1. Bulk update Property.predicted_price
            Property.objects.bulk_update(
                [Property(id=id, predicted_price=price) for id, price in zip(active_ids_list, active_prices)],
                ['predicted_price'], 
                batch_size=2000
            )
            
            # 2. Bulk create Predictions
            Prediction.objects.bulk_create(
                [Prediction(property_id=id, ml_model=ml_model_obj, predicted_price=price) 
                 for id, price in zip(active_ids_list, active_prices)],
                batch_size=2000,
                ignore_conflicts=True
            )
        
        print(f"{len(active_ids_list)} properties updated successfully")
        
        return len(active_ids_list)


