# TechMind API - imagen de contenedor
FROM python:3.12-slim

# Evita archivos .pyc y activa logs sin buffer
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Instala dependencias primero (mejor uso de la caché de capas)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia el código de la aplicación y los artefactos del modelo
COPY api/ ./api/
COPY dashboard/ ./dashboard/
COPY modelo/ ./modelo/

EXPOSE 8000

# Arranca la API. Si USAR_OCI=true, descargará el modelo desde OCI al iniciar.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
