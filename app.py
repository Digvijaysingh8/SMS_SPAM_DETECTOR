from fastapi import FastAPI
from pydantic import BaseModel
import pickle


app = FastAPI()


with open("model/spam_classifier.pkl", "rb") as file:
    model = pickle.load(file)



class SMSInput(BaseModel):
    message: str



@app.get("/")
def home():
    return {
        "message": "SMS Spam Classifier API is running"
    }

@app.post("/predict")
def predict_sms(data: SMSInput):

    message = data.message

   
    prediction = model.predict([message])[0]

   
    probabilities = model.predict_proba([message])[0]

    
    confidence = max(probabilities)

   
    label = "spam" if prediction == "spam" else "ham"

    return {
        "message": message,
        "prediction": label,
        "confidence": round(float(confidence), 4)
    }