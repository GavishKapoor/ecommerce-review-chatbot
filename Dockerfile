# Dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Must match app_port in README.md
ENV PORT=8080

CMD ["python", "app.py"]