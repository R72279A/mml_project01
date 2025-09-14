import joblib
import pandas as pd

# Load model
package = joblib.load('best_property_model.pkl')
model = package['model']

# Example property: 1200 sqft, 3 BHK, ₹12,000/sqft
X_new = pd.DataFrame([{'area_sqft': 12000, 'bhk_num': 4, 'price_per_sqft': 12000}])
predicted_price = model.predict(X_new)
print(f'Predicted price: ₹{predicted_price[0]:,.0f}')
