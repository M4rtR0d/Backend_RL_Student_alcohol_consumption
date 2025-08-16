import pandas as pd
import numpy as np

# Crear un DataFrame con nombres de columnas con mayúsculas para probar
columnas_mayusculas = [
    'School', 'Sex', 'Age', 'Address', 'Famsize', 'Pstatus', 'Medu', 'Fedu',
    'Mjob', 'Fjob', 'Reason', 'Guardian', 'Traveltime', 'Studytime', 'Failures',
    'Schoolsup', 'Famsup', 'Paid', 'Activities', 'Nursery', 'Higher', 'Internet', 'Romantic',
    'Famrel', 'Freetime', 'Goout', 'Dalc', 'Walc', 'Health', 'Absences', 'G_prev_avg', 
    'alcohol_total'
]

# Crear un DataFrame con nombres de columnas con minúsculas
columnas_minusculas = [
    'school', 'sex', 'age', 'address', 'famsize', 'pstatus', 'medu', 'fedu',
    'mjob', 'fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
    'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
    'famrel', 'freetime', 'goout', 'dalc', 'walc', 'health', 'absences', 'G_prev_avg', 
    'alcohol_total'
]

# Datos de ejemplo
datos_ejemplo = [
    "0", "0", "15", "0", "0", "0", "0", "0",
    "0", "0", "0", "0", "1", "1", "0",
    "1", "1", "1", "1", "1", "1", "1", "1",
    "1", "1", "1", "1", "1", "1", "0", "15", "2"
]

print("=== VERIFICACIÓN DE NOMBRES DE COLUMNAS ===")

# Probar con nombres en mayúsculas
print("\n1. Probando con nombres en mayúsculas:")
df_mayusculas = pd.DataFrame([datos_ejemplo], columns=columnas_mayusculas)
print(f"Columnas: {list(df_mayusculas.columns)}")

# Probar con nombres en minúsculas
print("\n2. Probando con nombres en minúsculas:")
df_minusculas = pd.DataFrame([datos_ejemplo], columns=columnas_minusculas)
print(f"Columnas: {list(df_minusculas.columns)}")

# Mostrar las diferencias
print("\n3. Diferencias entre mayúsculas y minúsculas:")
for i, (may, min) in enumerate(zip(columnas_mayusculas, columnas_minusculas)):
    if may != min:
        print(f"   {i+1:2d}. {may} vs {min}")

# Basándome en el error, parece que el modelo espera nombres con mayúsculas
print("\n4. Nombres de columnas que el modelo espera (según el error):")
columnas_esperadas = [
    'School', 'Sex', 'Age', 'Address', 'Famsize', 'Pstatus', 'Medu', 'Fedu',
    'Mjob', 'Fjob', 'Reason', 'Guardian', 'Traveltime', 'Studytime', 'Failures',
    'Schoolsup', 'Famsup', 'Paid', 'Activities', 'Nursery', 'Higher', 'Internet', 'Romantic',
    'Famrel', 'Freetime', 'Goout', 'Dalc', 'Walc', 'Health', 'Absences', 'G_prev_avg', 
    'alcohol_total'
]

for i, col in enumerate(columnas_esperadas, 1):
    print(f"   {i:2d}. {col}")

print("\n=== CONCLUSIÓN ===")
print("El modelo espera nombres de columnas con mayúsculas en la primera letra.")
print("Necesitamos actualizar el backend para usar estos nombres.")

