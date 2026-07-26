import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from typing import List, Optional
import warnings

from ml_config import MLConfig

warnings.filterwarnings("ignore")

class EdaHelper:
    """Tools for exploratory data analysis of Amsterdam properties"""

    def __init__(self, data: pd.DataFrame):
        self.data = data

    def plot_distribution(self, column: str, figsize: tuple = (12, 5)) -> None:
        """
        Plot a histogram with KDE and QQ-plot to assess normality.

        Args:
            column: Name of the column to analyze
            figsize: Figure size (width, height)
        """

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Histogram with KDE
        sns.histplot(self.data[column], bins=30, kde=True, ax=axes[0])
        axes[0].set_title(f'Distribution of {column}')
        axes[0].set_xlabel(column)
        axes[0].set_ylabel('Frequency')

        # QQ plot
        stats.probplot(self.data[column].dropna(), dist="norm", plot=axes[1])
        axes[1].set_title(f'QQ plot of {column}')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_counts(self, column: str, top_n: int = 10) -> None:
        """
        Plot a bar chart of the N most frequent values.

        Args:
            column: Name of the categorical column
            top_n: Number of most frequent values to show
        """

        counts = self.data[column].value_counts().head(top_n)

        plt.figure(figsize=(10, 6))
        sns.barplot(x=counts.index, y=counts.values, palette='viridis')
        plt.title(f'Top {top_n} {column} by Frequency')
        plt.xlabel(column)
        plt.ylabel('Count')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()

    def plot_boxplot_by_category(self, categorical_col: str, numerical_col: str, top_n: int = 10) -> None:
        """
        Plot a boxplot of a numeric variable grouped by categories.

        Args:
            categorical_col: Categorical column to group by
            numerical_col: Numeric column to analyze
            top_n: Number of top categories to show
        """

        data_clean = self.data.dropna(subset=[categorical_col, numerical_col])

        if data_clean.empty:
            print(f"No valid data for '{categorical_col}' or '{numerical_col}'")
            return
        
        top_categories = data_clean[categorical_col].value_counts().head(top_n).index
        filtered_data = data_clean[data_clean[categorical_col].isin(top_categories)]
        
        category_order = (filtered_data.groupby(categorical_col)[numerical_col]
                         .median()
                         .sort_values(ascending=False)
                         .index)
        
        plt.figure(figsize=(12, 6))
        sns.boxplot(x=categorical_col, y=numerical_col,
                   data=filtered_data, order=category_order, palette='Set2')
        plt.title(f'{numerical_col} by {categorical_col}')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()

    def plot_correlation_heatmap(self, columns: List[str], figsize: tuple = (12, 8)) -> None:
        """
        Plot a correlation heatmap for numeric variables.

        Args:
            columns: List of numeric columns to correlate
            figsize: Figure size (width, height)
        """

        corr_matrix = self.data[columns].corr().round(2)

        plt.figure(figsize=figsize)
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.show()

    def calculate_vif(self, columns: List[str]) -> pd.DataFrame:
        """
        Compute the Variance Inflation Factor to detect multicollinearity.
        Where:
            VIF > 10: High multicollinearity
            VIF > 5: Moderate multicollinearity
            VIF < 5: Low multicollinearity

        Args:
            columns: List of numeric columns to compute VIF for

        Returns:
            DataFrame with columns ['Variable', 'VIF']
        """
        
        data_clean = self.data[columns].dropna()
        
        vif_data = pd.DataFrame()
        vif_data["Variable"] = columns
        vif_data["VIF"] = [variance_inflation_factor(data_clean.values, i) 
                           for i in range(len(columns))]
        
        vif_sorted = vif_data.sort_values('VIF', ascending=False)
        
        print("Variance Inflation Factor (VIF)")
        for idx, row in vif_sorted.iterrows():
            vif_value = row['VIF']
            warning = ""
            if vif_value > 10:
                warning = " -> HIGH multicollinearity"
            elif vif_value > 5:
                warning = " -> MODERATE multicollinearity"
            print(f"{row['Variable']:30s}: {vif_value:8.2f}{warning}")

        return vif_sorted

    def summary_statistics(self, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Generate summary statistics for numeric columns.

        Args:
            columns: List of columns to summarize (None for all numeric)

        Returns:
            DataFrame with descriptive statistics
        """
        
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        summary = self.data[columns].describe().T
        summary['missing'] = self.data[columns].isnull().sum()
        summary['missing_pct'] = (summary['missing'] / len(self.data) * 100).round(2)
        
        return summary
    
    def plot_price_per_sqm_by_neighborhood(self) -> None:
        """
        Plot price per square meter by neighborhood.
        Creates the price_per_sqm column if it does not exist.
        """
        
        if 'price_per_sqm' not in self.data.columns:
            if 'price' in self.data.columns and 'living_area' in self.data.columns:
                self.data['price_per_sqm'] = self.data['price'] / self.data['living_area']
        
        data_clean = self.data.dropna(subset=['neighborhood', 'price_per_sqm'])
        
        neighborhood_stats = (data_clean.groupby('neighborhood')['price_per_sqm']
                             .agg(['median', 'count'])
                             .sort_values('median', ascending=False)
                             .head(15))
        
        plt.figure(figsize=(12, 6))
        plt.barh(neighborhood_stats.index, neighborhood_stats['median'], color='steelblue')
        plt.xlabel('Average Price per m² (€)')
        plt.ylabel('Neighborhood')
        plt.title('Top 15 Neighborhoods by Price per Square Meter')
        plt.tight_layout()
        plt.show()

    def plot_scatter_matrix(self, columns: List[str], figsize: tuple = (12, 12)) -> None:
        """
        Pair plot (scatter matrix) to explore relationships between multiple variables.
        Useful for detecting linear/non-linear relationships, multivariate outliers,
        and visualizing bivariate distributions.

        Args:
            columns: List of numeric columns to include
            figsize: Figure size (width, height)
        """
        import seaborn as sns

        data_subset = self.data[columns].dropna()

        sns.pairplot(data_subset, diag_kind='kde', corner=True,
                     plot_kws={'alpha': 0.6}, diag_kws={'linewidth': 2})
        plt.suptitle('Scatter Matrix - Relationships between Variables', y=1.02)
        plt.tight_layout()
        plt.show()

    def plot_boolean_boxplots(self, bool_columns: List[str], target: str = 'price',
                              figsize: tuple = None) -> None:
        """
        Boxplots of the target variable for each boolean feature.
        Useful for comparing the price distribution based on the presence/absence of amenities.

        Args:
            bool_columns: Boolean columns (e.g.: has_garden, has_balcony)
            target: Target variable to compare
            figsize: Figure size (None for automatic)
        """
        # Filter only columns that exist
        available_cols = [col for col in bool_columns if col in self.data.columns]

        if not available_cols:
            print(f"The boolean columns are not available: {bool_columns}")
            return

        n_cols = len(available_cols)

        if figsize is None:
            figsize = (5 * min(n_cols, 3), 5 * ((n_cols + 2) // 3))

        # Create grid of subplots
        n_filas = (n_cols + 2) // 3
        n_subplot_cols = min(n_cols, 3)

        fig, axes = plt.subplots(n_filas, n_subplot_cols, figsize=figsize)
        axes = axes.flatten() if n_cols > 1 else [axes]

        for i, col in enumerate(available_cols):
            data_plot = self.data[[col, target]].dropna()
            sns.boxplot(data=data_plot, x=col, y=target, ax=axes[i], palette='Set2')
            axes[i].set_title(f'{target} by {col}')
            axes[i].set_xlabel(col.replace('_', ' ').title())
            axes[i].set_ylabel(target.title())

        # Hide extra axes
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle(f'Impact of Boolean Features on {target.title()}', y=1.02, fontsize=14)
        plt.tight_layout()
        plt.show()

    def plot_scatter(self, x: str, y: str, hue: Optional[str] = None,
                     figsize: tuple = (10, 6), alpha: float = 0.6) -> None:
        """
        Scatter plot with optional categorization.

        Args:
            x: X-axis variable
            y: Y-axis variable
            hue: Categorical variable to color points (optional)
            figsize: Figure size (width, height)
            alpha: Point transparency (0-1)
        """
        plt.figure(figsize=figsize)

        if hue and hue in self.data.columns:
            sns.scatterplot(data=self.data, x=x, y=y, hue=hue, alpha=alpha, s=50)
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        else:
            sns.scatterplot(data=self.data, x=x, y=y, alpha=alpha, s=50, color='steelblue')

        plt.title(f'{y} vs {x}' + (f' by {hue}' if hue else ''))
        plt.xlabel(x)
        plt.ylabel(y)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def plot_outliers_analysis(self, column: str, method: str = 'IQR',
                               threshold: float = 1.5, visualize: bool = True) -> dict:
        """
        Detect and visualize outliers in a numeric variable.

        Args:
            column: Name of the column to analyze
            method: Detection method ('IQR' or 'zscore')
            threshold: For IQR: multiplier (default 1.5). For zscore: num of deviations
            visualize: If True, shows outlier plots

        Returns:
            Dictionary with outlier statistics
        """
        if column not in self.data.columns:
            print(f"ERROR: Column '{column}' does not exist")
            return {}
        
        data_clean = self.data[column].dropna()
        
        if method.lower() == 'iqr':
            Q1 = data_clean.quantile(0.25)
            Q3 = data_clean.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            outliers_mask = (data_clean < lower_bound) | (data_clean > upper_bound)
            
        elif method.lower() == 'zscore':
            from scipy import stats as sp_stats
            z_scores = np.abs(sp_stats.zscore(data_clean))
            outliers_mask = z_scores > threshold
            lower_bound = data_clean.mean() - threshold * data_clean.std()
            upper_bound = data_clean.mean() + threshold * data_clean.std()
        else:
            print(f"ERROR: Invalid method '{method}'.")
            return {}

        outliers = data_clean[outliers_mask]
        n_outliers = len(outliers)
        pct_outliers = (n_outliers / len(data_clean) * 100)

        # Statistics
        stats_dict = {
            'column': column,
            'method': method,
            'total_values': len(data_clean),
            'n_outliers': n_outliers,
            'pct_outliers': pct_outliers,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'outlier_values': outliers.tolist()
        }
        
        print(f"OUTLIER ANALYSIS - {column.upper()} ({method.upper()} method)")
        if method.lower() == 'iqr':
            print(f"Q1: {Q1:.2f}")
            print(f"Q3: {Q3:.2f}")
            print(f"IQR: {IQR:.2f}")
        print(f"Lower bound: {lower_bound:.2f}")
        print(f"Upper bound: {upper_bound:.2f}")
        print(f"\nOutliers detected: {n_outliers} ({pct_outliers:.1f}%)")

        # Visualization
        if visualize and n_outliers > 0:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Boxplot
            axes[0].boxplot(data_clean, vert=False)
            axes[0].axvline(lower_bound, color='red', linestyle='--', label='Bounds')
            axes[0].axvline(upper_bound, color='red', linestyle='--')
            axes[0].scatter(outliers, [1]*len(outliers), color='red', s=50, 
                          alpha=0.6, label=f'Outliers ({n_outliers})')
            axes[0].set_xlabel(column)
            axes[0].set_title(f'Box Plot - {column}')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # Scatter plot with outliers highlighted
            indices = data_clean.index
            colors = ['red' if outlier else 'steelblue'
                     for outlier in outliers_mask]
            axes[1].scatter(range(len(data_clean)), data_clean,
                          c=colors, alpha=0.6, s=30)
            axes[1].axhline(lower_bound, color='red', linestyle='--',
                          linewidth=2, label='Bounds')
            axes[1].axhline(upper_bound, color='red', linestyle='--', linewidth=2)
            axes[1].set_xlabel('Index')
            axes[1].set_ylabel(column)
            axes[1].set_title(f'Highlighted Outliers - {column}')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        return stats_dict
    
    
    def plot_missing_data(self, figsize: tuple = (12, 6)) -> pd.DataFrame:
        """
        Visualize and analyze missing data.

        Args:
            figsize: Figure size (width, height)

        Returns:
            DataFrame with missing data statistics
        """
        missing_count = self.data.isnull().sum()
        missing_pct = (missing_count / len(self.data) * 100).round(2)
        
        missing_df = pd.DataFrame({
            'Column': missing_count.index,
            'Missing_Count': missing_count.values,
            'Missing_Pct': missing_pct.values
        })
        
        missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values(
            'Missing_Count', ascending=False
        )
        
        if len(missing_df) == 0:
            print("No Missing Data.")
            return missing_df

        print("Missing Data Analysis:")
        print(missing_df.to_string(index=False))

        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Bar chart
        colors = ['red' if pct > 50 else 'orange' if pct > 20 else 'gold'
                 for pct in missing_df['Missing_Pct']]
        axes[0].barh(missing_df['Column'], missing_df['Missing_Pct'], color=colors)
        axes[0].set_xlabel('Percentage of Missing Data (%)')
        axes[0].set_title('Missing Data by Column')
        axes[0].grid(True, alpha=0.3, axis='x')

        # Missing matrix (sample)
        sample_size = min(100, len(self.data))
        missing_matrix = self.data.isnull().iloc[:sample_size]

        axes[1].imshow(missing_matrix.T, cmap='RdYlGn_r', aspect='auto', interpolation='nearest')
        axes[1].set_yticks(range(len(missing_matrix.columns)))
        axes[1].set_yticklabels(missing_matrix.columns, fontsize=8)
        axes[1].set_xlabel('Sample Index')
        axes[1].set_title(f'Missing Data Matrix (first {sample_size} rows)')
        
        plt.tight_layout()
        plt.show()
        
        return missing_df
    
    def create_derived_features(self, return_df: bool = True) -> pd.DataFrame:
        """
        Create common derived features for real estate analysis.
        Features created: price_per_sqm, rooms_per_sqm, year_built_category,
        living_area_category, property_age.

        Args:
            return_df: If True, returns DataFrame with new columns

        Returns:
            DataFrame with derived features
        """
        df = self.data.copy()
        features_created = []

        print("CREATION OF DERIVED FEATURES")

        # Price per m²
        if 'price' in df.columns and 'living_area' in df.columns:
            df['price_per_sqm'] = df['price'] / df['living_area']
            features_created.append('price_per_sqm')
            print("Created: price_per_sqm")

        # Rooms per m²
        if 'rooms' in df.columns and 'living_area' in df.columns:
            df['rooms_per_sqm'] = df['rooms'] / df['living_area']
            features_created.append('rooms_per_sqm')
            print("Created: rooms_per_sqm")

        # Year built categories
        if 'year_built' in df.columns:
            bins = [0, 1945, 1975, 2000, 2024]
            labels = ['Pre-1945', '1945-1975', '1975-2000', 'Post-2000']
            df['year_built_category'] = pd.cut(df['year_built'], bins=bins, labels=labels)
            features_created.append('year_built_category')
            print("Created: year_built_category")

        # Living area categories
        if 'living_area' in df.columns:
            bins = [0, 50, 100, 150, 1000]
            labels = ['Small (<50m²)', 'Medium (50-100m²)', 'Large (100-150m²)', 'Very Large (>150m²)']
            df['living_area_category'] = pd.cut(df['living_area'], bins=bins, labels=labels)
            features_created.append('living_area_category')
            print("Created: living_area_category")

        # Property age
        if 'year_built' in df.columns:
            current_year = MLConfig.CURRENT_YEAR
            df['property_age'] = current_year - df['year_built']
            features_created.append('property_age')
            print("Created: property_age")

        print(f"Total features created: {len(features_created)}")

        if return_df:
            return df
        else:
            self.data = df
            return df

    def plot_feature_comparison(self, features: List[str], target: str = 'price',
                               figsize: tuple = None) -> None:
        """
        Compare the impact of multiple categorical features on the target variable.

        Args:
            features: List of categorical columns to compare
            target: Target variable
            figsize: Figure size (None for automatic)
        """
        available_features = [f for f in features if f in self.data.columns]

        if not available_features:
            print(f"ERROR: No feature available: {features}")
            return

        n_features = len(available_features)

        if figsize is None:
            n_cols = min(3, n_features)
            n_filas = (n_features + n_cols - 1) // n_cols
            figsize = (6 * n_cols, 5 * n_filas)

        fig, axes = plt.subplots(n_filas, n_cols, figsize=figsize)
        axes = axes.flatten() if n_features > 1 else [axes]

        for i, feature in enumerate(available_features):
            data_clean = self.data[[feature, target]].dropna()

            # Compute medians and sort
            medians = data_clean.groupby(feature)[target].median().sort_values(ascending=False)

            sns.boxplot(data=data_clean, x=feature, y=target,
                       order=medians.index, ax=axes[i], palette='Set2')
            axes[i].set_title(f'{target.title()} by {feature}')
            axes[i].set_xlabel(feature.replace('_', ' ').title())
            axes[i].set_ylabel(target.title())
            axes[i].tick_params(axis='x', rotation=45)

        # Hide extra axes
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle(f'Comparison of Feature Impact on {target.title()}',
                    y=1.02, fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
