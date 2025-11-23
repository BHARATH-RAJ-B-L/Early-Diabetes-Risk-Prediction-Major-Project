import requests
import json

print("="*80)
print("BACKEND API DIAGNOSTIC TEST")
print("="*80)

BASE_URL = "http://localhost:8000"

# Test 1: Health Check
print("\n[1/3] Testing Health Endpoint...")
try:
    response = requests.get(f"{BASE_URL}/api/health", timeout=3)
    print(f"  ✓ Status Code: {response.status_code}")
    data = response.json()
    print(f"  Status: {data['status']}")
    print(f"  Model Loaded: {data['model_loaded']}")
except Exception as e:
    print(f"  ✗ Error: {e}")
    exit(1)

# Test 2: Model Status
print("\n[2/3] Testing Model Status Endpoint...")
try:
    response = requests.get(f"{BASE_URL}/api/model/status", timeout=3)
    print(f"  ✓ Status Code: {response.status_code}")
    data = response.json()
    print(f"  Model Loaded: {data['model_loaded']}")
    print(f"  Input Features: {data['input_features']}")
    if data.get('training_date'):
        print(f"  Training Date: {data['training_date']}")
        print(f"  Test F1: {data.get('test_f1', 'N/A')}")
        print(f"  Test AUC: {data.get('test_auc', 'N/A')}")
except Exception as e:
    print(f"  ✗ Error: {e}")

# Test 3: Prediction
print("\n[3/3] Testing Prediction Endpoint...")
sample_data = {
    "Age": 45,
    "Gender": "Male",
    "Polyuria": "Yes",
    "Polydipsia": "Yes",
    "sudden weight loss": "No",
    "weakness": "Yes",
    "Polyphagia": "No",
    "Genital thrush": "No",
    "visual blurring": "No",
    "Itching": "Yes",
    "Irritability": "No",
    "delayed healing": "Yes",
    "partial paresis": "No",
    "muscle stiffness": "Yes",
    "Alopecia": "No",
    "Obesity": "Yes"
}

try:
    response = requests.post(
        f"{BASE_URL}/api/predict",
        json=sample_data,
        headers={"Content-Type": "application/json"},
        timeout=10
    )
    print(f"  Status Code: {response.status_code}")
    
    if response.status_code == 200:
        print("  ✓ Prediction Successful!")
        data = response.json()
        print(f"  Probability: {data['probability']:.4f}")
        print(f"  Label: {data['label']}")
        print(f"  Risk Level: {data['risk_level']}")
        print(f"  Top 3 Attention Features:")
        for i, (feat, weight) in enumerate(list(data['attention_weights'].items())[:3]):
            print(f"    {i+1}. {feat}: {weight:.4f}")
    else:
        print(f"  ✗ Prediction Failed!")
        print(f"  Response: {response.text}")
        
except Exception as e:
    print(f"  ✗ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("TEST COMPLETE")
print("="*80)
