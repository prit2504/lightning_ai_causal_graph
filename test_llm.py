import requests
import json
 
# Replace with your Ollama server URL and model name
OLLAMA_URL = "http://nav0357:19434/api/generate"  # or your custom URL
MODEL_NAME = "qwen3:14b"  # replace with your model
 
def test_ollama():
    payload = {
        "model": MODEL_NAME,
        "prompt": "What is black hole",
        "stream": False
    }
 
    try:
        response = requests.post(OLLAMA_URL, json=payload)
 
        if response.status_code == 200:
            data = response.json()
            print("✅ Model is working!")
            print("Response:\n", data.get("response"))
        else:
            print("❌ Failed with status code:", response.status_code)
            print(response.text)
 
    except Exception as e:
        print("❌ Error connecting to Ollama:", str(e))
 
 
test_ollama()