# House Price Prediction Project


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# dataset created inside code (prices in lakhs/crores)
data = {
    'LotArea':     [8500, 9600, 11250, 9550, 14260, 14115, 10084, 10382],
    'OverallQual': [7, 6, 7, 7, 8, 5, 5, 7],   # quality rating
    'YearBuilt':   [2003, 1976, 2001, 1915, 2000, 1993, 2004, 2006],  # year of construction
    'GrLivArea':   [1710, 1262, 1786, 1717, 2198, 1362, 1694, 2090],  # living area size
    'FullBath':    [2, 2, 2, 1, 2, 1, 2, 2],   # number of bathrooms
    'Parking':     [2, 2, 2, 3, 3, 2, 2, 3],   # parking spaces
    'SalePrice':   [75_00_000, 65_00_000, 90_00_000, 55_00_000, 
                    1_20_00_000, 60_00_000, 1_50_00_000, 85_00_000]   # house price in INR
}
df = pd.DataFrame(data)

# selecting features (X) and target (y)
X = df[['LotArea', 'OverallQual', 'YearBuilt', 'GrLivArea', 'FullBath', 'Parking']]
y = df['SalePrice']

# splitting dataset into training and testing parts
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# using Random Forest model (better than simple linear regression)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# predicting prices for test data
y_pred = model.predict(X_test)

# printing evaluation results
print("\n==============================================")
print("MODEL PERFORMANCE REPORT")
print("==============================================")
print(f"Mean Absolute Error   : {mean_absolute_error(y_test, y_pred):,.0f}")
print(f"Mean Squared Error    : {mean_squared_error(y_test, y_pred):,.0f}")
print(f"Root Mean Squared Err : {np.sqrt(mean_squared_error(y_test, y_pred)):,.0f}")
print(f"R² Score              : {r2_score(y_test, y_pred):.2f}")
print("==============================================")

# predicting price for a new house
new_house = pd.DataFrame({
    'LotArea':     [12000],
    'OverallQual': [8],
    'YearBuilt':   [2010],
    'GrLivArea':   [2000],
    'FullBath':    [2],
    'Parking':     [2]
})
predicted_price = model.predict(new_house)[0]

# function to show price in lakhs/crores
def format_price_in_indian(num):
    if num >= 1e7:
        return f"{num/1e7:.2f} Crores"
    elif num >= 1e5:
        return f"{num/1e5:.2f} Lakhs"
    else:
        return f"{num:,.0f}"

print("\n==============================================")
print("NEW HOUSE PRICE ESTIMATION")
print("==============================================")
print("Features: LotArea=12000, Qual=8, Year=2010, Area=2000, Bath=2, Parking=2")
print("Predicted Price:", format_price_in_indian(predicted_price))
print("==============================================")
