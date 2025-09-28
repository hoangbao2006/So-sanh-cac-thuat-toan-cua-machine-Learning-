import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error

# ----- Bước 1: Tạo dữ liệu giả -----
np.random.seed(42)
n_samples = 200

year = np.random.randint(2000, 2023, n_samples)   
km_driven = np.random.randint(5000, 200000, n_samples)  
engine = np.random.randint(800, 3000, n_samples)  
seats = np.random.choice([4, 5, 7], n_samples)    

price = (
    (2025 - year) * (-15000) +        
    (engine * 200) +                  
    (seats * 5000) +                  
    (-0.05 * km_driven) +             
    np.random.randint(-20000, 20000, n_samples)   
)

data = pd.DataFrame({
    "year": year,
    "km_driven": km_driven,
    "engine": engine,
    "seats": seats,
    "price": price
})

X = data.drop(columns=["price"])
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----- Bước 2: Khai báo các model -----
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "SVM": SVR(kernel="rbf"),
    "KNN": KNeighborsRegressor(n_neighbors=5)
}

# ----- Bước 3: Train và đánh giá -----
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    results.append([name, r2, mse])

# ----- Bước 4: Xuất kết quả -----
results_df = pd.DataFrame(results, columns=["Model", "R2 Score", "MSE"])
print("📊 Kết quả so sánh các thuật toán ML:\n")
print(results_df)
