import numpy as np
import pickle
import os
backend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'backend')
model_path = os.path.join(backend_dir, 'traffic_model.pkl')

model = pickle.load(open(model_path, "rb"))

def predict_traffic(day, cars, bikes, bus, truck, total, hour, is_peak):
    """Business logic for traffic scoring and ML prediction"""
    data = np.array([[day, cars, bikes, bus, truck, total, hour, is_peak]])
    if total >= 40:
        return 0
    elif total >= 20:
        return 1
    else:
        return model.predict(data)[0]