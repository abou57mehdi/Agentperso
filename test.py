import os, requests

API_KEY = os.getenv("GEMINI_API_KEY")
url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
payload = {"contents":[{"parts":[{"text":"Hello, how are you?"}]}]}
headers = {"Content-Type":"application/json","X-goog-api-key": API_KEY}

resp = requests.post(url, headers=headers, json=payload)
print(resp.status_code, resp.text)
