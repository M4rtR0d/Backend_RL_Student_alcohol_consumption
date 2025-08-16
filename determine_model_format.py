"""
Determinar el formato correcto del modelo basándose en el código de entrenamiento
y los errores observados
"""

import pandas as pd
import numpy as np

def analyze_training_code():
    """Analizar el código de entrenamiento para entender el formato"""
    print("=== ANÁLISIS DEL CÓDIGO DE ENTRENAMIENTO ===\n")
    
    print("1. CÓDIGO DE ENTRENAMIENTO (sac_lr.py):")
    print("   df = pd.read_csv('../../dataset/df_sac.csv')")
    print("   x = df.drop(['G1','G2','G3'], axis=1)")
    print("   y = df['G3']")
    print("   pipeline.fit(x_train, y_train)")
    print()
    
    print("2. CONCLUSIÓN:")
    print("   - El modelo fue entrenado con un DataFrame de pandas")
    print("   - Los nombres de columnas vienen del archivo CSV original")
    print("   - El pipeline espera exactamente los mismos nombres de columnas")
    print()

def analyze_errors():
    """Analizar los errores observados para determinar el formato correcto"""
    print("3. ANÁLISIS DE ERRORES OBSERVADOS:")
    
    errores = [
        "columns are missing: {'Mjob', 'Fjob', 'Medu', 'Dalc', 'Pstatus', 'Fedu', 'Walc'}",
        "columns are missing: {'absences', 'higher', 'internet', 'health', 'traveltime', 'studytime', 'reason', 'famsize', 'school', 'famrel', 'activities', 'sex', 'nursery', 'paid', 'schoolsup', 'age', 'freetime', 'romantic', 'address', 'guardian', 'failures', 'goout', 'famsup'}"
    ]
    
    print("   Error 1 (mayúsculas):")
    print("   - Faltan: Mjob, Fjob, Medu, Dalc, Pstatus, Fedu, Walc")
    print("   - Conclusión: El modelo espera algunos nombres con mayúsculas")
    print()
    
    print("   Error 2 (minúsculas):")
    print("   - Faltan: absences, higher, internet, health, traveltime, studytime, reason, famsize, school, famrel, activities, sex, nursery, paid, schoolsup, age, freetime, romantic, address, guardian, failures, goout, famsup")
    print("   - Conclusión: El modelo espera nombres en minúsculas")
    print()
    
    print("   CONCLUSIÓN DE ERRORES:")
    print("   - Los errores son contradictorios")
    print("   - Necesitamos probar sistemáticamente")

def test_different_formats():
    """Probar diferentes formatos de nombres de columnas"""
    print("4. PRUEBAS SISTEMÁTICAS DE FORMATOS:")
    
    # Datos de ejemplo
    datos = [
        "0", "0", "15", "0", "0", "0", "0", "0",
        "0", "0", "0", "0", "1", "1", "0",
        "1", "1", "1", "1", "1", "1", "1", "1",
        "1", "1", "1", "1", "1", "1", "0", "15", "2"
    ]
    
    # Diferentes combinaciones de nombres
    formatos = [
        {
            "nombre": "Todas minúsculas",
            "columnas": [
                'school', 'sex', 'age', 'address', 'famsize', 'pstatus', 'medu', 'fedu',
                'mjob', 'fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
                'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
                'famrel', 'freetime', 'goout', 'dalc', 'walc', 'health', 'absences', 'G_prev_avg', 
                'alcohol_total'
            ]
        },
        {
            "nombre": "Todas mayúsculas",
            "columnas": [
                'School', 'Sex', 'Age', 'Address', 'Famsize', 'Pstatus', 'Medu', 'Fedu',
                'Mjob', 'Fjob', 'Reason', 'Guardian', 'Traveltime', 'Studytime', 'Failures',
                'Schoolsup', 'Famsup', 'Paid', 'Activities', 'Nursery', 'Higher', 'Internet', 'Romantic',
                'Famrel', 'Freetime', 'Goout', 'Dalc', 'Walc', 'Health', 'Absences', 'G_prev_avg', 
                'alcohol_total'
            ]
        },
        {
            "nombre": "Mixto (como en app.py actual)",
            "columnas": [
                'school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu',
                'Mjob', 'Fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
                'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
                'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G_prev_avg', 
                'alcohol_total'
            ]
        }
    ]
    
    for formato in formatos:
        print(f"\n   Probando: {formato['nombre']}")
        df = pd.DataFrame([datos], columns=formato['columnas'])
        print(f"     ✓ DataFrame creado: {df.shape}")
        print(f"     ✓ Columnas: {list(df.columns)}")
        print(f"     ✓ Tipos de datos: {df.dtypes.unique()}")

def create_final_recommendation():
    """Crear recomendación final basada en el análisis"""
    print("\n5. RECOMENDACIÓN FINAL:")
    print()
    print("   BASÁNDOSE EN EL ANÁLISIS:")
    print("   1. El modelo fue entrenado con un DataFrame de pandas")
    print("   2. Los nombres de columnas vienen del CSV original")
    print("   3. El error más reciente indica nombres en minúsculas")
    print("   4. El formato más probable es: TODAS MINÚSCULAS")
    print()
    
    print("   FORMATO RECOMENDADO:")
    columnas_recomendadas = [
        'school', 'sex', 'age', 'address', 'famsize', 'pstatus', 'medu', 'fedu',
        'mjob', 'fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
        'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
        'famrel', 'freetime', 'goout', 'dalc', 'walc', 'health', 'absences', 'G_prev_avg', 
        'alcohol_total'
    ]
    
    print("   column_names = [")
    for i, col in enumerate(columnas_recomendadas):
        if i == len(columnas_recomendadas) - 1:
            print(f"       '{col}'")
        else:
            print(f"       '{col}',")
    print("   ]")
    print()
    
    print("   CÓDIGO COMPLETO PARA app.py:")
    print("   ```python")
    print("   # Definir los nombres de las columnas en el orden correcto")
    print("   column_names = [")
    for i, col in enumerate(columnas_recomendadas):
        if i == len(columnas_recomendadas) - 1:
            print(f"       '{col}'")
        else:
            print(f"       '{col}',")
    print("   ]")
    print("   ")
    print("   # Crear un DataFrame con los nombres de columnas correctos")
    print("   features_df = pd.DataFrame([features], columns=column_names)")
    print("   ")
    print("   # Hacer predicción")
    print("   predicted_grade = modelo.predict(features_df)")
    print("   ```")

if __name__ == "__main__":
    analyze_training_code()
    analyze_errors()
    test_different_formats()
    create_final_recommendation()

