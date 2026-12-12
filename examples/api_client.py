"""Call a running EmotionNet API (start it with: emotionnet serve)."""

import sys

import httpx

URL = "http://localhost:8000"
image = sys.argv[1] if len(sys.argv) > 1 else "photo.jpg"

print(httpx.get(f"{URL}/health").json())
with open(image, "rb") as fh:
    print(httpx.post(f"{URL}/predict", files={"file": fh}).json())
with open(image, "rb") as fh:
    faces = httpx.post(f"{URL}/predict/faces", files={"file": fh}).json()
print(f"{faces['count']} face(s):", [f["label"] for f in faces["faces"]])
with open(image, "rb") as fh, open("annotated.png", "wb") as out:
    out.write(httpx.post(f"{URL}/annotate", files={"file": fh}).content)
print("saved annotated.png")
