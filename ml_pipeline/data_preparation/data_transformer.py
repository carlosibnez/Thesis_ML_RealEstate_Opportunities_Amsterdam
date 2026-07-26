import pandas as pd
import numpy as np
import warnings

from geopy.distance import geodesic
from ml_pipeline.ml_config import MLConfig

warnings.filterwarnings("ignore")


class DataTransformer:
    """
    Transforms raw data into data ready for ML.

    Includes:
        - Data cleaning (duplicates, outliers, missing values)
        - Feature engineering (spatial, ratios, amenities, neighborhood)
        - Encoding of categorical variables
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    # DATA CLEANING

    def _remove_duplicates(self):
        """Remove duplicate properties by URL."""
        initial = len(self.df)
        self.df = self.df.drop_duplicates(subset=['url'], keep='first')
        removed = initial - len(self.df)
        print(f"- Duplicates removed: {removed}")

    def _filter_valid_properties(self):
        """
        Filter valid properties.

        Criteria:
        - price >= 100,000 (Reasonable minimum in Amsterdam, discarding corrupt prices)
        - price <= 10,000,000 (Reasonable maximum, discarding corrupt prices)
        - living_area >= 10 m² (Discards corrupt properties)
        - city == 'amsterdam' (City being analyzed)
        """
        initial = len(self.df)

        if 'city' in self.df.columns:
            self.df['city'] = self.df['city'].str.lower().str.strip()

        mask = (self.df['price'] >= 100_000) & (self.df['price'] <= 10_000_000)
        if 'living_area' in self.df.columns:
            mask &= self.df['living_area'].isna() | (self.df['living_area'] >= 10)
        if 'city' in self.df.columns:
            mask &= self.df['city'] == 'amsterdam'

        self.df = self.df[mask]

        removed = initial - len(self.df)

        print(f"- Invalid properties filtered: {removed}")

    def _remove_outliers(self, threshold=None):
        """
        Removes outliers using IQR on the main numeric columns.

        Args:
            threshold: IQR multiplier (None = use from configuration, default = 1.5)
        """
        # Use configuration threshold if not specified
        threshold = threshold if threshold is not None else MLConfig.IQR_THRESHOLD

        initial = len(self.df)

        # Detect numeric columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        # Filter only base columns relevant for IQR
        iqr_columns = [col for col in ['price', 'living_area', 'rooms', 'bedrooms', 'bathrooms']
                       if col in numeric_cols]
        
        for col in iqr_columns:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            if IQR == 0:
                continue
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR

            self.df = self.df[
                (self.df[col] >= lower) &
                (self.df[col] <= upper)
            ]
        
        removed = initial - len(self.df)
        print(f"- Outliers removed (IQR threshold={threshold}): {removed} ({removed/initial*100:.1f}%)")

    def _fill_missing_values(self):
        """
        Fill missing values.

        Criteria:
         - numeric = median
         - binary = False
         - categorical = 'Unknown'
        """
        # Numeric: Median
        num_cols = [c for c in ['living_area', 'rooms', 'bedrooms', 'bathrooms', 'year_built', 'floor']
                    if c in self.df.columns]
        if num_cols:
            self.df[num_cols] = self.df[num_cols].fillna(self.df[num_cols].median())

        # Binary: False
        bool_cols = [c for c in ['has_balcony', 'has_garden', 'is_furnished', 'has_parking']
                     if c in self.df.columns]
        if bool_cols:
            self.df[bool_cols] = self.df[bool_cols].fillna(False).astype(int)

        # Categorical: 'Unknown'
        if 'neighborhood' in self.df.columns:
            self.df['neighborhood'] = (
                self.df['neighborhood']
                .fillna('Unknown')
                .replace('', 'Unknown')
                .str.strip()
                .replace('', 'Unknown')
            )
        
        print(f"- Missing values filled")


    # FEATURE ENGINEERING

    def _create_basic_features(self):
        """Basic features (property_age)"""
        # Property age
        if 'year_built' in self.df.columns:
            self.df['property_age'] = MLConfig.CURRENT_YEAR - self.df['year_built']
            self.df['property_age'] = self.df['property_age'].clip(lower=0)

        print(f"- Basic feature created: property_age")

    def _create_spatial_features(self):
        """Geospatial features (distance to center)"""
        if 'latitude' in self.df.columns and 'longitude' in self.df.columns:
            # Distance to center (Dam Square)
            self.df['distance_to_center_km'] = self._haversine_distance(
                self.df['latitude'],
                self.df['longitude'],
                MLConfig.DAM_SQUARE_LAT,
                MLConfig.DAM_SQUARE_LON
            )
            
            # Use median distance to avoid losing these rows
            median_dist = self.df['distance_to_center_km'].median()
            self.df['distance_to_center_km'] = self.df['distance_to_center_km'].fillna(median_dist)

            # Central zone (< 2km)
            self.df['is_central'] = (self.df['distance_to_center_km'] < 2).astype(int)

            print(f"- Spatial features created: distance_to_center_km, is_central")

    @staticmethod
    def _haversine_distance(lat1, lon1, lat2, lon2):
        """Computes distance in km between coordinates"""
        R = 6371  # Earth radius in km
        
        lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
        lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
        
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        
        return R * c
    
    def _create_amenity_score(self):
        """Amenity score"""
        amenity_cols = ['has_balcony', 'has_garden', 'is_furnished', 'has_parking']

        self.df['amenity_score'] = 0
        for col in amenity_cols:
            if col in self.df.columns:
                self.df['amenity_score'] += self.df[col].astype(int)

        print(f"- Feature created: amenity_score")

    def _create_ratios(self):
        """Ratios (bedroom_ratio, bathroom_ratio, area_per_room, etc.)"""
        # Bedroom ratio
        if 'bedrooms' in self.df.columns and 'rooms' in self.df.columns:
            self.df['bedroom_ratio'] = np.where(
                self.df['rooms'] > 0,
                self.df['bedrooms'] / self.df['rooms'],
                0
            )
        
        # Bathroom ratio
        if 'bathrooms' in self.df.columns and 'rooms' in self.df.columns:
            self.df['bathroom_ratio'] = np.where(
                self.df['rooms'] > 0,
                self.df['bathrooms'] / self.df['rooms'],
                0
            )
        
        # Area per room
        if 'living_area' in self.df.columns and 'rooms' in self.df.columns:
            self.df['area_per_room'] = np.where(
                self.df['rooms'] > 0,
                self.df['living_area'] / self.df['rooms'],
                0
            )
        
        # Area per bedroom
        if 'living_area' in self.df.columns and 'bedrooms' in self.df.columns:
            self.df['area_per_bedroom'] = np.where(
                self.df['bedrooms'] > 0,
                self.df['living_area'] / self.df['bedrooms'],
                0
            )
        
        print(f"- Ratio features created: bedroom_ratio, bathroom_ratio, area_per_room, area_per_bedroom")

    def _create_neighborhood_stats(self):
        """
        Neighborhood features from official statistics (WOZ gemeente Amsterdam, 2025).
        """
        if 'neighborhood' not in self.df.columns:
            print("- ERROR: Column 'neighborhood' not found")
            return

        if not MLConfig.NEIGHBORHOOD_STATS:
            MLConfig._load_neighborhood_stats()

        stats = MLConfig.NEIGHBORHOOD_STATS

        # Properties without an identified neighborhood ('Unknown') receive the Amsterdam average
        amsterdam = stats.get('Amsterdam', {'woz_value': 524_416, 'housing_stock': 486_767, 'avg_area_m2': 74.13})
        woz_map = {k: v['woz_value'] for k, v in stats.items()}
        area_map = {k: v['avg_area_m2'] for k, v in stats.items()}
        stock_map = {k: v['housing_stock'] for k, v in stats.items()}
        woz_map['Unknown'] = amsterdam['woz_value']
        area_map['Unknown'] = amsterdam['avg_area_m2']
        stock_map['Unknown'] = amsterdam['housing_stock']
        self.df['neighborhood_avg_price'] = self.df['neighborhood'].map(woz_map).fillna(amsterdam['woz_value'])
        self.df['neighborhood_avg_area'] = self.df['neighborhood'].map(area_map).fillna(amsterdam['avg_area_m2'])
        self.df['neighborhood_property_count'] = self.df['neighborhood'].map(stock_map).fillna(amsterdam['housing_stock'])

        print("- Neighborhood features created from official WOZ Amsterdam data")

    # ENCODING

    def _encode_categorical(self):
        """
        Encoding of categorical variables:
        - property_type: one-hot (nominal, no natural order)
        - energy_label: ordinal (A++ > ... > G)
        """
        encoded_cols = []

        # property_type: One-hot, leaving 'apartment' as the base category
        if 'property_type' in self.df.columns:
            ptype_dummies = pd.get_dummies(
                self.df['property_type'],
                prefix='property_type',
                drop_first=True,
            ).astype(int)

            # Fill with 0 if the category does not appear in the dataset
            expected_cols = ['property_type_house', 'property_type_studio', 'property_type_room']
            for col in expected_cols:
                if col not in ptype_dummies.columns:
                    ptype_dummies[col] = 0
            ptype_dummies = ptype_dummies[expected_cols]

            self.df = pd.concat([self.df, ptype_dummies], axis=1)
            encoded_cols.append('property_type (one-hot)')

        # energy_label: Ordinal
        if 'energy_label' in self.df.columns:
            self.df['energy_label_encoded'] = (
                self.df['energy_label']
                .map(MLConfig.ENERGY_LABEL_MAPPING)
                .fillna(1)
                .astype(int)
            )
            encoded_cols.append('energy_label')

        if encoded_cols:
            print(f"- Encoding done: {', '.join(encoded_cols)}")

    def _convert_boolean_columns(self):
        """Convert binaries to 0/1"""
        bool_cols = ['has_balcony', 'has_garden', 'is_furnished', 'has_parking']

        for col in bool_cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(int)

        print(f"- Binaries converted to 0/1")

    # MAIN METHOD

    def transform(self) -> pd.DataFrame:
        """
        Full transformation pipeline, covering both cleaning and feature engineering.

        Includes:
        1. Remove duplicates
        2. Filter valid properties
        3. Remove outliers
        4. Fill missing values
        5. Create basic features
        6. Create spatial features
        7. Create amenity score
        8. Create ratios
        9. Create neighborhood statistics
        10. Encoding of categorical variables
        11. Convert binaries

        Returns:
            pd.DataFrame: Transformed dataset
        """
        print("\nDATA TRANSFORMATION:")

        print("\n[1/3] DATA CLEANING")
        self._remove_duplicates()
        self._filter_valid_properties()
        self._remove_outliers()
        self._fill_missing_values()

        print("\n[2/3] BASIC FEATURE ENGINEERING")
        self._create_basic_features()
        self._create_amenity_score()
        self._create_ratios()
        self._create_spatial_features()
        self._create_neighborhood_stats()

        print("\n[3/3] ENCODING")
        self._encode_categorical()
        self._convert_boolean_columns()

        print(f"\nTRANSFORMATION COMPLETE")
        print(f"- Final dataset: {len(self.df)} rows (properties), {len(self.df.columns)} columns")

        return self.df
