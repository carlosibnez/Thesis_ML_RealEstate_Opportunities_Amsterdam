from django.db import models
from django.core.exceptions import ValidationError
from typing import Optional
from .constants import (
    get_validation_error, 
    PROPERTY_TYPES, 
    PROPERTY_TYPES_CHOICES,
    MODEL_TYPES_CHOICES,
)

class Property(models.Model):
    """Real estate property in Amsterdam"""

    # Basic information
    title = models.CharField(max_length=500)
    description = models.TextField(blank=True)
    property_type = models.CharField(
        max_length=50, 
        choices=PROPERTY_TYPES_CHOICES,
        default='apartment'
    )
    url = models.URLField(unique=True)
    
    # Price (sale price)
    price = models.DecimalField(max_digits=10, decimal_places=2, help_text="Sale price in euros")
    predicted_price = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)

    # Location
    address = models.CharField(max_length=500)
    neighborhood = models.CharField(max_length=200, blank=True)
    city = models.CharField(max_length=100, default='Amsterdam')
    zip_code = models.CharField(max_length=10, blank=True, help_text="Zip code")
    latitude = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)

    # Features
    living_area = models.FloatField(null=True, blank=True, help_text="m²")
    rooms = models.IntegerField(null=True, blank=True)
    bedrooms = models.IntegerField(null=True, blank=True)
    bathrooms = models.IntegerField(null=True, blank=True, help_text="Number of bathrooms")

    # Construction features
    year_built = models.IntegerField(null=True, blank=True, help_text="Year built")
    floor = models.IntegerField(null=True, blank=True, help_text="Floor number")
    energy_label = models.CharField(max_length=10, blank=True, help_text="Energy label (A, B, C, etc.)")

    # Extras
    has_balcony = models.BooleanField(default=False)
    has_garden = models.BooleanField(default=False)
    is_furnished = models.BooleanField(default=False)
    has_parking = models.BooleanField(default=False)

    scraped_at = models.DateTimeField(auto_now_add=True)
    listed_since = models.CharField(max_length=50, blank=True, help_text="Date the listing has been on the market since")
    updated_at = models.DateTimeField(auto_now=True)
    is_active = models.BooleanField(default=True)
    
    class Meta:
        verbose_name_plural = "Properties"
        ordering = ['-scraped_at']
        indexes = [
            models.Index(fields=['neighborhood'], name='idx_neighborhood'),
            models.Index(fields=['property_type'], name='idx_property_type'),
            models.Index(fields=['price'], name='idx_price'),
            models.Index(fields=['living_area'], name='idx_living_area'),
            models.Index(fields=['predicted_price'], name='idx_predicted_price'),
            models.Index(fields=['is_active'], name='idx_is_active'),
            models.Index(fields=['zip_code'], name='idx_zip_code'),
            models.Index(fields=['is_active', 'predicted_price'], name='idx_active_predicted'),
            models.Index(fields=['neighborhood', 'price'], name='idx_neigh_price'),
        ]
    
    def __str__(self):
        return f"{self.title} - €{self.price}"
    
    def clean(self) -> None:
        """
        Validate model fields before saving.

        Uses centralized validations from properties.constants to
        ensure consistency with serializers and tests.
        """
        errors = {}

        # Validate price
        error_msg = get_validation_error('price', self.price)
        if error_msg:
            errors['price'] = error_msg

        # Validate living area
        error_msg = get_validation_error('living_area', self.living_area)
        if error_msg:
            errors['living_area'] = error_msg

        # Validate property type
        if self.property_type and self.property_type not in PROPERTY_TYPES:
            errors['property_type'] = f"Invalid property type. Must be one of: {PROPERTY_TYPES}"

        # Validate rooms
        error_msg = get_validation_error('rooms', self.rooms)
        if error_msg:
            errors['rooms'] = error_msg

        error_msg = get_validation_error('bedrooms', self.bedrooms)
        if error_msg:
            errors['bedrooms'] = error_msg

        error_msg = get_validation_error('bathrooms', self.bathrooms)
        if error_msg:
            errors['bathrooms'] = error_msg

        # Validate year built
        error_msg = get_validation_error('year_built', self.year_built)
        if error_msg:
            errors['year_built'] = error_msg

        # Validate coordinates
        error_msg = get_validation_error('latitude', self.latitude)
        if error_msg:
            errors['latitude'] = error_msg
        
        error_msg = get_validation_error('longitude', self.longitude)
        if error_msg:
            errors['longitude'] = error_msg
        
        error_msg = get_validation_error('floor', self.floor)
        if error_msg:
            errors['floor'] = error_msg
        
        if errors:
            raise ValidationError(errors)
    
    def save(self, *args, **kwargs) -> None:
        """Override save to validate before saving"""
        self.full_clean()  # Calls clean() and field validators
        super().save(*args, **kwargs)

    @property
    def price_per_sqm(self) -> Optional[float]:
        """Price per square meter"""
        if self.living_area and self.living_area > 0:
            return float(self.price) / self.living_area
        return None

class PropertyImage(models.Model):
    """Property images"""

    property = models.ForeignKey(Property, on_delete=models.CASCADE, related_name='images')
    image_url = models.URLField()
    order = models.IntegerField(default=0)
    
    class Meta:
        ordering = ['order']
    
    def __str__(self):
        return f"Image {self.order} - {self.property.title[:30]}"

class MLModel(models.Model):
    """Machine Learning model"""

    name = models.CharField(max_length=200)
    model_type = models.CharField(max_length=50, choices=MODEL_TYPES_CHOICES)
    version = models.CharField(max_length=50)

    # Validation metrics (CV-5)
    r2_val = models.FloatField(null=True, blank=True, help_text="R² Score on cross-validation (CV-5)")
    rmse_val = models.FloatField(null=True, blank=True, help_text="RMSE on cross-validation (CV-5)")
    mae_val = models.FloatField(null=True, blank=True, help_text="MAE on cross-validation (CV-5)")
    mape_val = models.FloatField(null=True, blank=True, help_text="MAPE on cross-validation (CV-5)")
    medae_val = models.FloatField(null=True, blank=True, help_text="MedAE on cross-validation (CV-5)")
    me_val = models.FloatField(null=True, blank=True, help_text="ME on cross-validation (CV-5)")
    mpe_val = models.FloatField(null=True, blank=True, help_text="MPE on cross-validation (CV-5)")

    # Standard deviations of metrics (CV)
    r2_val_std = models.FloatField(null=True, blank=True, help_text="Standard deviation of R² across folds")
    rmse_val_std = models.FloatField(null=True, blank=True, help_text="Standard deviation of RMSE across folds")
    mae_val_std = models.FloatField(null=True, blank=True, help_text="Standard deviation of MAE across folds")

    # Train metrics
    r2_train = models.FloatField(null=True, blank=True, help_text="R² on the training set")
    rmse_train = models.FloatField(null=True, blank=True, help_text="RMSE on the training set")
    mae_train = models.FloatField(null=True, blank=True, help_text="MAE on the training set")

    # Test metrics (Holdout 20%)
    r2_test = models.FloatField(null=True, blank=True, help_text="R² on the test set (holdout)")
    rmse_test = models.FloatField(null=True, blank=True, help_text="RMSE on the test set (holdout)")
    mae_test = models.FloatField(null=True, blank=True, help_text="MAE on the test set (holdout)")
    mape_test = models.FloatField(null=True, blank=True, help_text="MAPE on the test set (holdout)")

    # Overfitting and performance
    overfitting_gap = models.FloatField(null=True, blank=True, help_text="Difference between R² train and R² val")
    training_time = models.FloatField(null=True, blank=True, help_text="Training time in seconds")

    # Dataset information
    n_samples = models.IntegerField(null=True, blank=True, help_text="Number of training samples")
    n_features = models.IntegerField(null=True, blank=True, help_text="Number of features")

    # Configuration
    hyperparameters = models.JSONField(null=True, blank=True)
    
    trained_at = models.DateTimeField(auto_now_add=True)
    is_active = models.BooleanField(default=False)
    
    class Meta:
        ordering = ['-trained_at']
    
    def __str__(self):
        return f"{self.name} v{self.version}"

class Prediction(models.Model):
    """Price prediction for a property"""

    property = models.ForeignKey(Property, on_delete=models.CASCADE, related_name='predictions')
    ml_model = models.ForeignKey(MLModel, on_delete=models.CASCADE)
    predicted_price = models.DecimalField(max_digits=10, decimal_places=2)
    predicted_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-predicted_at']

    def __str__(self):
        return f"Prediction {self.property.title[:30]} - €{self.predicted_price}"


class NeighborhoodStats(models.Model):
    """Official neighborhood statistics (WOZ gemeente Amsterdam, 2025)."""

    neighborhood = models.CharField(max_length=100, unique=True)
    area_code = models.CharField(max_length=10, blank=True)
    year = models.IntegerField(default=2025)

    woz_value = models.IntegerField(help_text="Official WOZ value in €")
    housing_stock = models.IntegerField(help_text="Total number of dwellings")
    housing_density = models.IntegerField(help_text="Dwellings per km²")
    population = models.IntegerField(help_text="Total population")
    avg_area_m2 = models.FloatField(help_text="Average dwelling size in m²")

    # Distribution by size
    area_0_40 = models.IntegerField(default=0)
    area_40_60 = models.IntegerField(default=0)
    area_60_80 = models.IntegerField(default=0)
    area_80_100 = models.IntegerField(default=0)
    area_100_plus = models.IntegerField(default=0)

    class Meta:
        verbose_name = "Neighborhood Stats"
        verbose_name_plural = "Neighborhood Stats"
        ordering = ['-woz_value']

    def __str__(self):
        return f"{self.neighborhood} - WOZ €{self.woz_value:,}"
