
from pydantic import BaseModel


class CustomerFeatures(BaseModel):
    tenure: int
    MonthlyCharges: float
    Contract: str
    PaymentMethod: str
    InternetService: str
    PhoneService: str
    MultipleLines: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str


class PredictionSingleRequest(BaseModel):
    input_data: CustomerFeatures



class PredictionBatchRequest(BaseModel):
    rows: list[CustomerFeatures]
