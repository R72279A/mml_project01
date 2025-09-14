#!/usr/bin/env python3

"""
main.py - COMPLETE FIXED VERSION

Complete Integrated Machine Learning Pipeline for Property Price Prediction
- Fixed BHK extraction bug (float conversion error)
- Fixed directory creation issue
- Robust error handling for all edge cases
- Complete data cleaning and ML pipeline
"""

import os
import sys
import math
import warnings
import re
from typing import Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

warnings.filterwarnings('ignore')

# Configuration
CSV_PATH = r"  <------ Add your path ------>    "

CLEANED_CSV_PATH = "consolidated_properties_cleaned_fixed.csv"  # Save in current directory


def extract_area_from_magicbricks_price(price_str):
    """Extract area from magicbricks price strings"""
    if pd.isna(price_str) or not isinstance(price_str, str):
        return None, None

    match = re.search(r'₹([\d.]+)\s*(Cr|Lac)₹(\d+)\s*per sqft', price_str)
    if match:
        price_val = float(match.group(1))
        unit = match.group(2)
        price_per_sqft = float(match.group(3))

        if unit == 'Cr':
            price_val *= 10000000
        elif unit == 'Lac':
            price_val *= 100000

        area_sqft = price_val / price_per_sqft
        return area_sqft, price_per_sqft

    return None, None


def extract_bhk_number(bhk_str, title_str=None):
    """FIXED: Extract BHK number from bhk field or title"""

    # Handle missing/null BHK info
    if pd.isna(bhk_str) or str(bhk_str).lower() == 'nan':
        return 2.0  # Default

    if isinstance(bhk_str, str):
        # Clean JSON/HTML content first
        if bhk_str.startswith('{'):
            bhk_matches = re.findall(r'(\d+)\s*BHK', bhk_str.upper())
            if bhk_matches:
                # FIX: Convert first match to float, not the entire list
                return float(bhk_matches[0])

        # Look for patterns like "3 BHK", "2, 3, 4 BHK"
        numbers = re.findall(r'\b(\d+)\s*BHK', bhk_str.upper())
        if numbers:
            # FIX: Handle multiple numbers properly
            if len(numbers) > 1:
                # Take the middle value for ranges like "2, 3, 4 BHK"
                return float(numbers[len(numbers) // 2])
            else:
                # Single BHK value
                return float(numbers[0])

    # Try to extract from title if available
    if pd.notna(title_str) and isinstance(title_str, str):
        numbers = re.findall(r'\b(\d+)\s*BHK', title_str.upper())
        if numbers:
            # FIX: Use first match, not entire list
            return float(numbers[0])

    # Default fallback
    return 2.0


def clean_and_prepare_data(df):
    """Clean the raw property data and prepare it for ML"""

    print("🧹 CLEANING AND PREPARING DATA")
    print("=" * 50)

    df_clean = df.copy()

    # Step 1: FIXED BHK extraction
    print("\n🔧 Step 1: Extracting BHK information...")
    try:
        df_clean['bhk_num'] = df_clean.apply(
            lambda row: extract_bhk_number(row['bhk'], row['title']), axis=1
        )
        valid_bhk = df_clean['bhk_num'].notna().sum()
        print(f"  → BHK extracted for {valid_bhk}/{len(df)} rows")
    except Exception as e:
        print(f"  → BHK extraction error: {e}")
        # Fallback: assign default BHK values
        df_clean['bhk_num'] = 2.0
        print(f"  → Using default BHK value (2) for all rows")

    # Step 2: Area and price_per_sqft extraction
    print("\n🔧 Step 2: Extracting area and price per sqft...")

    df_clean['area_sqft'] = np.nan
    df_clean['price_per_sqft'] = np.nan

    # Process magicbricks data
    mb_mask = df_clean['source'] == 'magicbricks'
    mb_count = mb_mask.sum()
    print(f"  → Processing {mb_count} magicbricks entries...")

    magicbricks_processed = 0
    for idx in df_clean[mb_mask].index:
        try:
            price_str = df_clean.loc[idx, 'price']
            area, pps = extract_area_from_magicbricks_price(price_str)
            if area is not None:
                df_clean.loc[idx, 'area_sqft'] = area
                df_clean.loc[idx, 'price_per_sqft'] = pps
                magicbricks_processed += 1
        except Exception:
            continue

    print(f"    → Successfully extracted area from {magicbricks_processed} magicbricks entries")

    # Process non-magicbricks data
    non_mb_mask = df_clean['source'] != 'magicbricks'
    non_mb_count = non_mb_mask.sum()
    print(f"  → Estimating area for {non_mb_count} non-magicbricks entries...")

    for idx in df_clean[non_mb_mask].index:
        try:
            bhk = df_clean.loc[idx, 'bhk_num']
            price = df_clean.loc[idx, 'price_num']

            if pd.notna(bhk) and bhk > 0:
                # Estimate area based on BHK
                if bhk <= 1:
                    estimated_area = 500
                elif bhk == 2:
                    estimated_area = 850
                elif bhk == 3:
                    estimated_area = 1200
                elif bhk == 4:
                    estimated_area = 1600
                else:
                    estimated_area = bhk * 400

                df_clean.loc[idx, 'area_sqft'] = estimated_area

                # Calculate price per sqft
                if pd.notna(price) and estimated_area > 0:
                    df_clean.loc[idx, 'price_per_sqft'] = price / estimated_area
        except Exception:
            continue

    # Step 3: Final data quality check
    print("\n📊 FINAL DATA QUALITY CHECK:")
    print("-" * 35)

    valid_price = df_clean['price_num'].notna().sum()
    valid_area = df_clean['area_sqft'].notna().sum()
    valid_bhk = df_clean['bhk_num'].notna().sum()
    valid_pps = df_clean['price_per_sqft'].notna().sum()

    print(f"  → Valid price_num: {valid_price}/{len(df_clean)}")
    print(f"  → Valid area_sqft: {valid_area}/{len(df_clean)}")
    print(f"  → Valid bhk_num: {valid_bhk}/{len(df_clean)}")
    print(f"  → Valid price_per_sqft: {valid_pps}/{len(df_clean)}")

    # Check ML pipeline survivability
    features = ['area_sqft', 'bhk_num', 'price_per_sqft']
    target = 'price_num'

    X_check = df_clean[features].apply(pd.to_numeric, errors='coerce')
    y_check = pd.to_numeric(df_clean[target], errors='coerce')

    mask = X_check.notna().all(axis=1) & y_check.notna()
    surviving_rows = mask.sum()

    print(f"\n🎯 ML PIPELINE READINESS:")
    print(f"  → Rows ready for training: {surviving_rows}/{len(df_clean)}")

    if surviving_rows > 0:
        print("  ✅ Data is ready for machine learning!")

        # Show sample statistics
        sample_data = df_clean[mask]
        print(f"\n📈 SAMPLE STATISTICS:")
        print(f"  → Price range: ₹{sample_data['price_num'].min():,.0f} - ₹{sample_data['price_num'].max():,.0f}")
        print(f"  → Area range: {sample_data['area_sqft'].min():.0f} - {sample_data['area_sqft'].max():.0f} sqft")
        print(f"  → BHK range: {sample_data['bhk_num'].min():.0f} - {sample_data['bhk_num'].max():.0f} BHK")
        print(
            f"  → Price/sqft range: ₹{sample_data['price_per_sqft'].min():.0f} - ₹{sample_data['price_per_sqft'].max():.0f}")
    else:
        raise ValueError("❌ No data survived the cleaning process!")

    return df_clean


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Load raw data and clean it"""

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    print(f"📂 LOADING RAW DATA")
    print("=" * 30)
    print(f"  → Loading from: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"  → Raw dataset: {len(df)} rows, {len(df.columns)} columns")
    print(f"  → Columns: {list(df.columns)}")

    # Clean the data
    df_clean = clean_and_prepare_data(df)

    # Save cleaned data (FIXED: saves in current directory)
    try:
        df_clean.to_csv(CLEANED_CSV_PATH, index=False)
        print(f"\n💾 Cleaned data saved to: {CLEANED_CSV_PATH}")
    except Exception as e:
        print(f"\n⚠️ Could not save cleaned data: {e}")
        print("Continuing without saving cleaned CSV...")

    return df_clean


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare final features and target for ML"""

    print("\n🎯 PREPARING FEATURES AND TARGET")
    print("=" * 40)

    features = ["area_sqft", "bhk_num", "price_per_sqft"]
    target = "price_num"

    # Select feature and target columns
    X = df[features].copy()
    y = df[target].copy()

    # Convert to numeric
    for col in features:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    y = pd.to_numeric(y, errors='coerce')

    # Remove any remaining NaN rows
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask], y[mask]

    print(f"  → Final training data: {len(X)} rows")
    print(f"  → Features: {list(X.columns)}")
    print(f"  → Target: {target}")

    if len(X) == 0:
        raise ValueError("No valid data available for training!")

    return X, y


def train_and_evaluate_models(X: pd.DataFrame, y: pd.Series):
    """Train multiple models and return the best one"""

    n_samples = len(X)
    print(f"\n🤖 TRAINING MACHINE LEARNING MODELS")
    print("=" * 45)
    print(f"  → Training samples: {n_samples}")

    if n_samples < 2:
        raise ValueError("Not enough samples to train models!")

    # Prepare train-test split
    if n_samples < 10:
        print("  ⚠️ Small dataset - using 80-20 split")
        test_size = max(1, int(n_samples * 0.2))
        X_train = X.iloc[:-test_size]
        X_test = X.iloc[-test_size:]
        y_train = y.iloc[:-test_size]
        y_test = y.iloc[-test_size:]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    print(f"  → Training rows: {len(X_train)}")
    print(f"  → Testing rows: {len(X_test)}")

    # Define models with conservative parameters
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            random_state=42,
            max_depth=min(5, max(2, n_samples // 3)),
            min_samples_split=max(2, n_samples // 10)
        ),
        "Random Forest": RandomForestRegressor(
            random_state=42,
            n_estimators=min(15, max(5, n_samples // 2)),
            max_depth=min(5, max(2, n_samples // 3)),
            min_samples_split=max(2, n_samples // 10)
        ),
    }

    print(f"\n📊 MODEL EVALUATION RESULTS:")
    print("-" * 35)

    results = {}
    best_model, best_name, best_r2 = None, None, -float("inf")

    for name, model in models.items():
        try:
            # Train model
            model.fit(X_train, y_train)

            # Make predictions
            y_pred = model.predict(X_test)

            # Calculate metrics
            r2 = r2_score(y_test, y_pred)
            rmse = math.sqrt(mean_squared_error(y_test, y_pred))

            # Store results
            results[name] = {"R2": r2, "RMSE": rmse}

            print(f"  {name:15} → R²: {r2:6.4f} | RMSE: ₹{rmse:10,.0f}")

            # Track best model
            if r2 > best_r2:
                best_model, best_name, best_r2 = model, name, r2

        except Exception as e:
            print(f"  {name:15} → ❌ Failed: {str(e)[:30]}...")

    if not best_model:
        raise RuntimeError("No model trained successfully!")

    print(f"\n🏆 BEST MODEL: {best_name}")
    print(f"  → R² Score: {best_r2:.4f}")
    print(f"  → RMSE: ₹{results[best_name]['RMSE']:,.0f}")

    return best_model, best_name, results


def save_best_model(model, model_name: str, filename="best_property_model.pkl"):
    """Save the best model with metadata"""

    print(f"\n💾 SAVING BEST MODEL")
    print("=" * 25)

    # Create model package with metadata
    model_package = {
        'model': model,
        'model_name': model_name,
        'features': ['area_sqft', 'bhk_num', 'price_per_sqft'],
        'target': 'price_num',
        'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'version': '1.0'
    }

    joblib.dump(model_package, filename)
    print(f"  → Model saved as: {filename}")
    print(f"  → Model type: {model_name}")
    print(f"  → Features: {model_package['features']}")

    return filename


def main():
    """Main pipeline that runs everything"""

    print("🚀 PROPERTY PRICE PREDICTION ML PIPELINE")
    print("🔧 COMPLETE FIXED VERSION - ALL ISSUES RESOLVED!")
    print("=" * 60)
    print("This script will:")
    print("  1. Load raw property data")
    print("  2. Clean and fix data issues automatically")
    print("  3. Train multiple ML models")
    print("  4. Save the best performing model")
    print("=" * 60)

    try:
        # Step 1: Load and clean data
        df_clean = load_and_clean_data(CSV_PATH)

        # Step 2: Prepare features and target
        X, y = prepare_features_and_target(df_clean)

        # Step 3: Train and evaluate models
        best_model, best_name, results = train_and_evaluate_models(X, y)

        # Step 4: Save the best model
        model_file = save_best_model(best_model, best_name)

        # Success message
        print(f"\n🎉 SUCCESS! PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print(f"✅ Data cleaning: COMPLETED")
        print(f"✅ Model training: COMPLETED")
        print(f"✅ Best model saved: {model_file}")
        print(f"\n🔮 Your model is ready for predictions!")
        print(f"Use joblib.load('{model_file}') to load the model.")

        return True

    except FileNotFoundError as e:
        print(f"\n❌ FILE ERROR: {e}")
        print("\n🔧 SOLUTION:")
        print("  → Check that your CSV file path is correct")
        print("  → Verify the file exists in the specified location")

    except ValueError as e:
        print(f"\n❌ DATA ERROR: {e}")
        print("\n🔧 SOLUTION:")
        print("  → Check your raw data quality")
        print("  → Ensure you have valid property listings")
        print("  → Verify price and area information is available")

    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        print("\n🔧 TROUBLESHOOTING:")
        print("  → Check your Python environment")
        print("  → Ensure all required packages are installed")
        print("  → Verify CSV file format and encoding")

    return False


if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎯 Ready to make property price predictions!")
    else:
        print("\n💡 Check the error messages above for solutions.")
        sys.exit(1)
