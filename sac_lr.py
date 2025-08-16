import json, time, sklearn
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RepeatedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from joblib import dump



df = pd.read_csv("../../dataset/df_sac.csv")
print(df.head())

x = df.drop(['G1','G2','G3'], axis=1)
y = df['G3']


numerical_features=x.select_dtypes(include=['int64','float64']).columns
categorical_features=x.select_dtypes(include=['object']).columns

numerical_pipeline = Pipeline([
  ('imputer', SimpleImputer(strategy='mean')),
  ('poly', PolynomialFeatures(degree=2, include_bias=False)),
  ('scaler',  StandardScaler())
])

categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_pipeline, numerical_features),
        ('cat', categorical_pipeline, categorical_features)
        ] 
    )

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', ElasticNet(max_iter=10000, random_state=42))
])



# Dividir datos en entrenamiento y prueba
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

param_grid =  {
  'regressor__alpha': [0.01, 0.01, 0.1, 1, 8],
  'regressor__l1_ratio': [0.1, 0.3, 0.5, 0.7, 1]

  }

grid = GridSearchCV(pipeline, param_grid=param_grid, scoring='r2', cv=5, n_jobs=-1)
grid.fit(x_train, y_train)

pipeline = grid.best_estimator_

y_pred_train = pipeline.predict(x_train)
y_pred_test = pipeline.predict(x_test)

# Obtener nombres de características transformadas de forma robusta
feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
reg = pipeline.named_steps['regressor']
coefficients = reg.coef_
intercept = reg.intercept_

# Evaluar métricas
mse_train = mean_squared_error(y_train, y_pred_train)
mse_test = mean_squared_error(y_test, y_pred_test)
rmse_train = np.sqrt(mse_train)
rmse_test = np.sqrt(mse_test)
mae_train = mean_absolute_error(y_train, y_pred_train)
mae_test = mean_absolute_error(y_test, y_pred_test)
r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)
cv_r2 = cross_val_score(pipeline, x, y, cv=5, scoring='r2')

# Mostrar resultados
print("=== MÉTRICAS DE EVALUACIÓN ===")
print(f"Train MSE: {mse_train:.4f}")
print(f"Test MSE: {mse_test:.4f}")
print(f"Train RMSE: {rmse_train:.4f}")
print(f"Test RMSE: {rmse_test:.4f}")
print(f"Train MAE: {mae_train:.4f}")
print(f"Test MAE: {mae_test:.4f}")
print(f"Train R²: {r2_train:.4f}")
print(f"Test R²: {r2_test:.4f}")
print("CV R² (5 folds):", cv_r2.mean(), "+/-", cv_r2.std())


metadata = {
  "model": "LinearRegression",
  "sklearn_version": sklearn.__version__,
  "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
  "metrics": {
    "mse_train": float(mse_train), "mse_test": float(mse_test),
    "rmse_train": float(rmse_train), "rmse_test": float(rmse_test),
    "mae_train": float(mae_train), "mae_test": float(mae_test),
    "r2_train": float(r2_train), "r2_test": float(r2_test)
  }
}

with open('sac_lr_metadata.json', 'w', encoding='utf-8') as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

dump(pipeline, 'sac_lr.pkl')
print("\nModelo guardado en 'sac_lr.pkl'")

# Mostrar coeficientes más importantes (con tolerancia a fallos)
try:
    if feature_names is None or coefficients is None or len(feature_names) != len(coefficients):
        num_features = len(coefficients) if coefficients is not None else 0
        feature_names = [f'feature_{i}' for i in range(num_features)]

    top = (
        pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})
        .assign(abs_coef=lambda d: np.abs(d['Coefficient']))
        .sort_values('abs_coef', ascending=False)
        .drop(columns='abs_coef')
        .head(10)
    )
    print("\n=== TOP 10 FEATURES MÁS IMPORTANTES ===")
    print(top)
except Exception as e:
    print("No fue posible calcular el TOP de características:", str(e))