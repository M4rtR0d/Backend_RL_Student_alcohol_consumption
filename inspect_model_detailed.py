"""
Script para determinar exactamente qué tipo y formato de datos espera el modelo sac_lr.pkl
"""

import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def inspect_model():
    print("=== INSPECCIÓN DETALLADA DEL MODELO sac_lr.pkl ===\n")
    
    try:
        # 1. CARGAR EL MODELO
        print("1. CARGANDO EL MODELO...")
        modelo = joblib.load('sac_lr.pkl')
        print(f"   ✓ Modelo cargado exitosamente")
        print(f"   ✓ Tipo: {type(modelo)}")
        print(f"   ✓ Es un pipeline: {hasattr(modelo, 'named_steps')}")
        
        # 2. ANALIZAR LA ESTRUCTURA DEL PIPELINE
        if hasattr(modelo, 'named_steps'):
            print("\n2. ESTRUCTURA DEL PIPELINE:")
            for step_name, step in modelo.named_steps.items():
                print(f"   - {step_name}: {type(step)}")
                
                # Analizar el preprocessor en detalle
                if step_name == 'preprocessor':
                    print("     Transformadores:")
                    for name, transformer, columns in step.transformers:
                        print(f"       * {name}: {type(transformer)}")
                        print(f"         Columnas: {list(columns)}")
                        print(f"         Número de columnas: {len(columns)}")
        
        # 3. CREAR DATOS DE PRUEBA CON DIFERENTES FORMATOS
        print("\n3. PROBANDO DIFERENTES FORMATOS DE DATOS:")
        
        # Datos de ejemplo
        datos_ejemplo = [
            "0", "0", "15", "0", "0", "0", "0", "0",
            "0", "0", "0", "0", "1", "1", "0",
            "1", "1", "1", "1", "1", "1", "1", "1",
            "1", "1", "1", "1", "1", "1", "0", "15", "2"
        ]
        
        # Probar diferentes combinaciones de nombres de columnas
        formatos_a_probar = [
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
                "nombre": "Mixto (como en el código actual)",
                "columnas": [
                    'school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu',
                    'Mjob', 'Fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
                    'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
                    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G_prev_avg', 
                    'alcohol_total'
                ]
            }
        ]
        
        for formato in formatos_a_probar:
            print(f"\n   Probando: {formato['nombre']}")
            try:
                df = pd.DataFrame([datos_ejemplo], columns=formato['columnas'])
                prediccion = modelo.predict(df)
                print(f"     ✓ ÉXITO - Predicción: {prediccion[0]:.2f}")
                print(f"     ✓ Formato correcto encontrado!")
                return formato['columnas']
            except Exception as e:
                print(f"     ✗ ERROR: {str(e)[:100]}...")
        
        # 4. PROBAR CON ARRAY DE NUMPY
        print("\n   Probando con array de numpy:")
        try:
            array_numpy = np.array(datos_ejemplo, dtype=np.float32).reshape(1, -1)
            prediccion = modelo.predict(array_numpy)
            print(f"     ✓ ÉXITO con numpy array - Predicción: {prediccion[0]:.2f}")
            print(f"     ✓ El modelo acepta arrays de numpy directamente")
            return "numpy_array"
        except Exception as e:
            print(f"     ✗ ERROR con numpy: {str(e)[:100]}...")
        
        return None
        
    except Exception as e:
        print(f"Error al cargar el modelo: {e}")
        return None

def create_test_data():
    """Crear datos de prueba para verificar el formato correcto"""
    print("\n4. CREANDO DATOS DE PRUEBA:")
    
    # Datos de ejemplo
    datos = [
        "0", "0", "15", "0", "0", "0", "0", "0",
        "0", "0", "0", "0", "1", "1", "0",
        "1", "1", "1", "1", "1", "1", "1", "1",
        "1", "1", "1", "1", "1", "1", "0", "15", "2"
    ]
    
    # Probar diferentes tipos de datos
    print("   Probando diferentes tipos de datos:")
    
    # Como strings
    try:
        df_strings = pd.DataFrame([datos], columns=[
            'school', 'sex', 'age', 'address', 'famsize', 'pstatus', 'medu', 'fedu',
            'mjob', 'fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
            'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
            'famrel', 'freetime', 'goout', 'dalc', 'walc', 'health', 'absences', 'G_prev_avg', 
            'alcohol_total'
        ])
        print(f"     ✓ DataFrame con strings: {df_strings.shape}")
        print(f"     Tipos: {df_strings.dtypes.unique()}")
    except Exception as e:
        print(f"     ✗ Error con strings: {e}")
    
    # Como números
    try:
        datos_numeros = [float(x) for x in datos]
        df_numeros = pd.DataFrame([datos_numeros], columns=[
            'school', 'sex', 'age', 'address', 'famsize', 'pstatus', 'medu', 'fedu',
            'mjob', 'fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
            'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
            'famrel', 'freetime', 'goout', 'dalc', 'walc', 'health', 'absences', 'G_prev_avg', 
            'alcohol_total'
        ])
        print(f"     ✓ DataFrame con números: {df_numeros.shape}")
        print(f"     Tipos: {df_numeros.dtypes.unique()}")
    except Exception as e:
        print(f"     ✗ Error con números: {e}")

if __name__ == "__main__":
    # Ejecutar la inspección
    formato_correcto = inspect_model()
    
    if formato_correcto:
        print(f"\n=== RESULTADO ===")
        print(f"Formato correcto encontrado: {formato_correcto}")
    else:
        print(f"\n=== RESULTADO ===")
        print("No se pudo determinar el formato correcto automáticamente")
        create_test_data()
    
    print("\n=== RECOMENDACIONES ===")
    print("1. Usa el formato que funcionó en la prueba")
    print("2. Asegúrate de que los nombres de columnas coincidan exactamente")
    print("3. Verifica que el número de columnas sea correcto (32)")
    print("4. El modelo espera un DataFrame de pandas, no un array de numpy")

