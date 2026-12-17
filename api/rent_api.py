from fastapi import FastAPI
import joblib
from pydantic import BaseModel, Field
import pandas as pd

app = FastAPI(title = 'AmeS Housing Prediction')
model = joblib.load('ames_pipeline.pkl')

class Transactions(BaseModel):
    BHK: int = Field(gt = 0)
    Size: int = Field(gt = 0)
    Area_Type: object
    City: object
    Furnishing_Status: object
    Tenant_Preferred: object
    Bathroom: int = Field(gt = 0)
    Point_of_Contract: object 


@app.get('/health')
def health():
    return {
        'status': 'running'
    }

@app.post('/predict')
def predict(transactions: Transactions):

    data = pd.DataFrame([{
        'BHK':  transactions.BHK,
        'Size': transactions.Size,
        'City': transactions.City,
        'Area_Type': transactions.Area_Type,
        'Furnishing_Status': transactions.Furnishing_Size,
        'Tenant_Preferred': transactions.Tenant_Preferred,
        'Bathroom': transactions.Bathroom,
        'Point_of_Contract': transactions.Point_of_Contract
    }])

    prediction = model.predict(data)

    return{
        'Rent prediction': prediction.round(2)
    } 

