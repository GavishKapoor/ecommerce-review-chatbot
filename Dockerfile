# Dockerfile — Hugging Face Spaces ke liye
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hugging Face Spaces hamesha port 7860 expect karta hai
ENV PORT=7860
EXPOSE 7860

CMD ["python", "app.py"]