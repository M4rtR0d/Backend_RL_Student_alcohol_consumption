"""
Requisitos del modelo sac_lr.pkl para hacer predicciones

Basado en el análisis del código de entrenamiento (sac_lr.py)
"""

import pandas as pd

print("=== REQUISITOS DEL MODELO sac_lr.pkl ===")

# 1. FORMATO DE ENTRADA
print("\n1. FORMATO DE ENTRADA:")
print("   - Tipo: DataFrame de pandas (pd.DataFrame)")
print("   - Shape: (n_samples, 32) donde n_samples es el número de predicciones")
print("   - No acepta arrays de numpy directamente")

# 2. NOMBRES DE COLUMNAS REQUERIDOS
print("\n2. NOMBRES DE COLUMNAS (en orden exacto):")
columnas_requeridas = [
    'school', 'sex', 'age', 'address', 'famsize', 'pstatus', 'medu', 'fedu',
    'mjob', 'fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
    'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
    'famrel', 'freetime', 'goout', 'dalc', 'walc', 'health', 'absences', 'G_prev_avg', 
    'alcohol_total'
]

for i, col in enumerate(columnas_requeridas, 1):
    print(f"   {i:2d}. {col}")

# 3. TIPOS DE DATOS
print("\n3. TIPOS DE DATOS:")
print("   - El modelo espera que las columnas sean del tipo correcto según su naturaleza:")
print("   - Columnas categóricas: object (strings)")
print("   - Columnas numéricas: int64 o float64")

# 4. PIPELINE DE PREPROCESAMIENTO
print("\n4. PIPELINE DE PREPROCESAMIENTO:")
print("   El modelo incluye un pipeline completo con:")
print("   - SimpleImputer para valores faltantes")
print("   - OneHotEncoder para variables categóricas")
print("   - PolynomialFeatures (grado 2) para variables numéricas")
print("   - StandardScaler para normalización")
print("   - ElasticNet como regresor final")

# 5. EJEMPLO DE USO CORRECTO
print("\n5. EJEMPLO DE USO CORRECTO:")
print("""
# Formato correcto:
datos = [
    "0", "0", "15", "0", "0", "0", "0", "0",
    "0", "0", "0", "0", "1", "1", "0",
    "1", "1", "1", "1", "1", "1", "1", "1",
    "1", "1", "1", "1", "1", "1", "0", "15", "2"
]

df = pd.DataFrame([datos], columns=columnas_requeridas)
prediccion = modelo.predict(df)
""")

# 6. PROBLEMAS COMUNES
print("\n6. PROBLEMAS COMUNES:")
print("   - Error: 'Specifying the columns using strings is only supported for dataframes'")
print("     Solución: Usar DataFrame de pandas, no array de numpy")
print("   - Error: 'Column names not found'")
print("     Solución: Asegurar que los nombres de columnas coincidan exactamente")
print("   - Error: 'Shape mismatch'")
print("     Solución: Verificar que hay exactamente 32 columnas en el orden correcto")

# 7. VALORES ESPERADOS
print("\n7. VALORES ESPERADOS POR COLUMNA:")
valores_esperados = {
    'school': ['0', '1'],  # 0=GP, 1=MS
    'sex': ['0', '1'],     # 0=F, 1=M
    'age': ['15', '16', '17', '18', '19', '20', '21', '22'],
    'address': ['0', '1'], # 0=U, 1=R
    'famsize': ['0', '1'], # 0=LE3, 1=GT3
    'pstatus': ['0', '1'], # 0=T, 1=A
    'medu': ['0', '1', '2', '3', '4'],  # Educación madre
    'fedu': ['0', '1', '2', '3', '4'],  # Educación padre
    'mjob': ['0', '1', '2', '3', '4'],  # Trabajo madre
    'fjob': ['0', '1', '2', '3', '4'],  # Trabajo padre
    'reason': ['0', '1', '2', '3'],     # Razón escuela
    'guardian': ['0', '1', '2'],        # Tutor
    'traveltime': ['1', '2', '3', '4'], # Tiempo viaje
    'studytime': ['1', '2', '3', '4'],  # Tiempo estudio
    'failures': ['0', '1', '2', '3', '4'], # Suspensos
    'schoolsup': ['0', '1'],            # Apoyo escolar
    'famsup': ['0', '1'],               # Apoyo familiar
    'paid': ['0', '1'],                 # Clases pagadas
    'activities': ['0', '1'],           # Actividades extra
    'nursery': ['0', '1'],              # Enfermería
    'higher': ['0', '1'],               # Educación superior
    'internet': ['0', '1'],             # Internet
    'romantic': ['0', '1'],             # Relación romántica
    'famrel': ['1', '2', '3', '4', '5'], # Relación familiar
    'freetime': ['1', '2', '3', '4', '5'], # Tiempo libre
    'goout': ['1', '2', '3', '4', '5'],   # Salir amigos
    'dalc': ['1', '2', '3', '4', '5'],    # Alcohol semana
    'walc': ['1', '2', '3', '4', '5'],    # Alcohol fin semana
    'health': ['1', '2', '3', '4', '5'],  # Salud
    'absences': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10'], # Faltas
    'G_prev_avg': ['0.0', '0.5', '1.0', ..., '20.0'],  # Promedio G1+G2
    'alcohol_total': ['2', '3', '4', '5', '6', '7', '8', '9', '10']  # dalc + walc
}

print("   Los valores deben ser strings que representen las categorías o números")
print("   según corresponda para cada variable.")

print("\n=== RESUMEN ===")
print("El modelo sac_lr.pkl requiere:")
print("✓ DataFrame de pandas con 32 columnas")
print("✓ Nombres de columnas exactos en el orden correcto")
print("✓ Valores como strings (incluso los numéricos)")
print("✓ Una fila por predicción")
print("✓ Pipeline completo que maneja el preprocesamiento automáticamente")

