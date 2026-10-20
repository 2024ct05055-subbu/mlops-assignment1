from fastapi.testclient import TestClient
from app import app

def test_health_route():
    with TestClient(app) as client:
        assert client.get('/health').status_code==200

def test_schema_validation():
    with TestClient(app) as client:
        assert client.post('/predict',json={'age':-1}).status_code==422
