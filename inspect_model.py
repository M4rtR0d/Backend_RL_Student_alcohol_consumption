import joblib
import pandas as pd
import numpy as np

# Cargar el modelo
modelo = joblib.load('sac_lr.pkl')

print("=== INSPECCIÓN DEL MODELO ===")
print(f"Tipo de modelo: {type(modelo)}")
print(f"Es un pipeline: {hasattr(modelo, 'named_steps')}")

if hasattr(modelo, 'named_steps'):
    print("\n=== PASOS DEL PIPELINE ===")
    for step_name, step in modelo.named_steps.items():
        print(f"Paso: {step_name} - Tipo: {type(step)}")
        
        if step_name == 'preprocessor':
            print("  Transformadores:")
            for name, transformer, columns in step.transformers:
                print(f"    - {name}: {type(transformer)} - Columnas: {list(columns)}")

# Crear datos de ejemplo para probar
print("\n=== DATOS DE ENTRENAMIENTO ORIGINALES ===")
print("El modelo fue entrenado con un DataFrame que tenía las siguientes columnas:")
columnas_originales = [
    'school', 'sex', 'age', 'address', 'famsize', 'pstatus', 'medu', 'fedu',
    'mjob', 'fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
    'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
    'famrel', 'freetime', 'goout', 'dalc', 'walc', 'health', 'absences', 'G_prev_avg', 
    'alcohol_total'
]
print(f"Número de columnas: {len(columnas_originales)}")
print("Columnas:", columnas_originales)

# Crear datos de prueba
print("\n=== PRUEBA CON DATOS DE EJEMPLO ===")
datos_ejemplo = [
    "0", "0", "15", "0", "0", "0", "0", "0",
    "0", "0", "0", "0", "1", "1", "0",
    "1", "1", "1", "1", "1", "1", "1", "1",
    "1", "1", "1", "1", "1", "1", "0", "15", "2"
]

# Crear DataFrame
df_ejemplo = pd.DataFrame([datos_ejemplo], columns=columnas_originales)
print("DataFrame de ejemplo creado:")
print(df_ejemplo.head())
print(f"Shape: {df_ejemplo.shape}")
print(f"Tipos de datos: {df_ejemplo.dtypes}")

# Intentar hacer predicción
try:
    prediccion = modelo.predict(df_ejemplo)
    print(f"\nPredicción exitosa: {prediccion[0]:.2f}")
except Exception as e:
    print(f"\nError en predicción: {e}")

# Verificar qué tipos de datos espera el preprocessor
if hasattr(modelo, 'named_steps') and 'preprocessor' in modelo.named_steps:
    preprocessor = modelo.named_steps['preprocessor']
    print("\n=== INFORMACIÓN DEL PREPROCESSOR ===")
    
    for name, transformer, columns in preprocessor.transformers:
        print(f"\nTransformador: {name}")
        print(f"  Tipo: {type(transformer)}")
        print(f"  Columnas: {list(columns)}")
        
        if hasattr(transformer, 'get_feature_names_out'):
            try:
                feature_names = transformer.get_feature_names_out()
                print(f"  Características de salida: {len(feature_names)}")
                print(f"  Primeras 5: {feature_names[:5]}")
            except:
                print("  No se pueden obtener nombres de características")
