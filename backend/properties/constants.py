from typing import Dict, Any, Optional


# Validation ranges for property fields
VALIDATION_RANGES = {
    'price': {
        'min': 0,
        'max': 50_000_000,
        'unit': 'EUR',
        'error_message': 'Price must be between €0 and €50M'
    },
    'living_area': {
        'min': 0,
        'max': 2000,
        'unit': 'm²',
        'error_message': 'Living area must be between 0 and 2000 m²'
    },
    'latitude': {
        'min': 52.0,
        'max': 53.0,
        'error_message': 'Latitude must be between 52.0 and 53.0 (Amsterdam)'
    },
    'longitude': {
        'min': 4.5,
        'max': 5.5,
        'error_message': 'Longitude must be between 4.5 and 5.5 (Amsterdam)'
    },
    'year_built': {
        'min': 1700,
        'max': 2030,
        'error_message': 'Year built must be between 1700 and 2030'
    },
    'rooms': {
        'min': 0,
        'max': 50,
        'error_message': 'Number of rooms must be between 0 and 50'
    },
    'bedrooms': {
        'min': 0,
        'max': 20,
        'error_message': 'Number of bedrooms must be between 0 and 20'
    },
    'bathrooms': {
        'min': 0,
        'max': 10,
        'error_message': 'Number of bathrooms must be between 0 and 10'
    },
    'floor': {
        'min': -1,  # Basement
        'max': 50,
        'error_message': 'Floor must be between -1 (basement) and 50'
    },
}


def get_validation_error(field_name: str, value: Any) -> Optional[str]:
    """
    Validate a field and return an error message if it is not valid.

    Args:
        field_name: Name of the field to validate
        value: Value to validate

    Returns:
        Error message, or None if the value is valid
    """
    # None is always valid (optional field)
    if value is None:
        return None

    # If no validation is defined, it is valid
    if field_name not in VALIDATION_RANGES:
        return None

    validation = VALIDATION_RANGES[field_name]

    # Validate minimum
    if 'min' in validation and value < validation['min']:
        return f"{validation['error_message']} (received: {value})"

    # Validate maximum
    if 'max' in validation and value > validation['max']:
        return f"{validation['error_message']} (received: {value})"

    return None


# Valid property types (choices for the model)
PROPERTY_TYPES_CHOICES = [
    ('apartment', 'Apartment'),
    ('house', 'House'),
    ('studio', 'Studio'),
    ('room', 'Room'),
]


# Simple list of types
PROPERTY_TYPES = [choice[0] for choice in PROPERTY_TYPES_CHOICES]


# Valid ML model types (choices for MLModel)
MODEL_TYPES_CHOICES = [
    ('baseline', 'Baseline'),
    ('linear', 'Linear Regression'),
    ('decision_tree', 'Decision Tree'),
    ('random_forest', 'Random Forest'),
    ('extra_trees', 'Extra Trees'),
    ('gradient_boosting', 'Gradient Boosting'),
    ('xgboost', 'XGBoost'),
    ('lightgbm', 'LightGBM'),
    ('stacking', 'Stacking'),
]


# Simple list of model types
MODEL_TYPES = [choice[0] for choice in MODEL_TYPES_CHOICES]
