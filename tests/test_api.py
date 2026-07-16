"""
Pruebas automatizadas de la API de TechMind.

Ejecutar desde la raíz del proyecto:
    pytest -v

Requiere que el modelo esté entrenado (python entrenar.py) para que la carga
en el arranque tenga artefactos disponibles.
"""

import io

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_salud(client):
    r = client.get("/salud")
    assert r.status_code == 200
    data = r.json()
    assert data["estado"] == "ok"
    assert data["modelo_cargado"] is True


def test_info(client):
    r = client.get("/info")
    assert r.status_code == 200
    data = r.json()
    assert "categorias" in data and len(data["categorias"]) == 7
    assert "metricas" in data


def test_categorias(client):
    r = client.get("/categorias")
    assert r.status_code == 200
    assert "Backend" in r.json()["categorias"]


def test_contenido_backend(client):
    payload = {
        "titulo": "Introducción a Spring Boot",
        "texto": "Creación de APIs REST utilizando Java y Spring Boot.",
    }
    r = client.post("/contenido", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["categoria"] == "Backend"
    assert 0.0 <= data["probabilidad"] <= 1.0
    assert isinstance(data["informacion_adicional"], list)
    assert isinstance(data["recomendaciones"], list)
    # Las probabilidades suman ~1
    assert abs(sum(data["probabilidades"].values()) - 1.0) < 0.01


def test_contenido_ciencia_datos(client):
    payload = {
        "titulo": "Clustering con K-Means",
        "texto": "Agrupamiento no supervisado con scikit-learn y pandas para segmentar datos.",
    }
    r = client.post("/contenido", json=payload)
    assert r.status_code == 200
    assert r.json()["categoria"] == "Ciencia de Datos"


def test_contenido_frontend(client):
    payload = {
        "titulo": "Componentes en React",
        "texto": "Cómo construir interfaces con componentes reutilizables y hooks en React y Tailwind CSS.",
    }
    r = client.post("/contenido", json=payload)
    assert r.status_code == 200
    assert r.json()["categoria"] == "Frontend"


def test_validacion_texto_vacio(client):
    r = client.post("/contenido", json={"titulo": "x", "texto": "   "})
    assert r.status_code == 422


def test_validacion_falta_texto(client):
    r = client.post("/contenido", json={"titulo": "solo titulo"})
    assert r.status_code == 422


def test_lote_json(client):
    payload = {
        "contenidos": [
            {"titulo": "API con FastAPI", "texto": "Construir una API REST con FastAPI y Python."},
            {"titulo": "Índices SQL", "texto": "Optimizar consultas con índices en PostgreSQL."},
        ]
    }
    r = client.post("/contenido/lote", json=payload)
    assert r.status_code == 200
    resultados = r.json()
    assert len(resultados) == 2
    assert all("categoria" in x for x in resultados)


def test_lote_csv(client):
    csv_contenido = (
        "titulo,texto\n"
        "Docker en produccion,Empaquetar y desplegar una aplicacion con Docker y Kubernetes.\n"
        "Seguridad de APIs,Proteger endpoints con OAuth 2.0 y JWT.\n"
    )
    archivo = io.BytesIO(csv_contenido.encode("utf-8"))
    r = client.post(
        "/contenido/lote-csv",
        files={"archivo": ("contenidos.csv", archivo, "text/csv")},
    )
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_lote_csv_sin_columna_texto(client):
    csv_malo = "titulo,otra\nx,y\n"
    archivo = io.BytesIO(csv_malo.encode("utf-8"))
    r = client.post(
        "/contenido/lote-csv",
        files={"archivo": ("malo.csv", archivo, "text/csv")},
    )
    assert r.status_code == 400
