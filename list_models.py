import os
import google.generativeai as genai

api_key = os.getenv("GEMINI_API_KEY") or "AIzaSyBIsdpzFwu1mho83D0zWY2akfhTueL9MyY"
genai.configure(api_key=api_key)

try:
    models = genai.list_models()
    for m in models:
        print(f"Name: {m.name} | Methods: {m.supported_generation_methods}")
except Exception as e:
    print("Error listing models:", e)
