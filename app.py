import numpy as np
import pandas as pd
from fastapi import FastAPI,HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from websockets import Origin
from joblib import load


# cargar el Modelo
name_model = 'sac_lr.pkl'
modelo = load(name_model)

app = FastAPI(
    title="Student Performance Prediction API",
    description="API for predicting student performance based on various features.",
    version="1.0.0" 
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://frontend-ai-mr-b3hqebd8fqbjh0f7.centralus-01.azurewebsites.net",
                   "http://localhost:5173",
                   "http://127.0.0.1:5500",
                   "http://localhost:5500",  # Para desarrollo local
                   "*"],
    allow_credentials=True, # Permitir credenciales
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],  # Permitir todos los métodos
    allow_headers=["*"],  # Permitir todos los encabezados
)

#Definir el esquema de entrada
class StudentData(BaseModel):
    features: list # Lista de características del estudiante

# Ruta de estado
@app.get("/status")
async def status():
    return {
        "status": True,
        "Modelo": name_model
    }

#Ruta de prediccion
@app.post("/predict")
async def predict(request: Request):
    data = await request.json()
    features = data.get("features")
    if features is None:
        raise HTTPException(status_code=400, detail="No se proporcionaron características (features)")
    
    try:
        # Validar que features sea una lista
        if not isinstance(features, list):
            raise HTTPException(status_code=400, detail="Las características deben ser una lista")
        
        # Definir los nombres de las columnas en el orden correcto (en minúsculas)
        column_names = [
            'school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu',
            'Mjob', 'Fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
            'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
            'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G_prev_avg', 
            'alcohol_total'
        ]
        
        # Crear un DataFrame con los nombres de columnas correctos
        features_df = pd.DataFrame([features], columns=column_names)
        
        # El modelo es un pipeline completo que maneja el preprocesamiento
        # Incluye imputación, codificación de variables categóricas, escalado, etc.
        predicted_grade = modelo.predict(features_df)
        
        # Para scikit-learn, la predicción ya es un array 1D
        pred_value = float(predicted_grade[0])
        
        # Asegurar que la predicción esté en el rango válido (0-20)
        pred_value = max(0, min(20, pred_value))
        
        return {
            "predicted_grade": round(pred_value, 2),
            "message": "Predicción exitosa usando modelo de regresión lineal ElasticNet"
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Error en el formato de datos: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno en la predicción: {str(e)}")
