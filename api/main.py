"""
API REST de TechMind.

Expone la clasificación temática, la extracción de palabras clave y la
recomendación de contenidos relacionados. Documentación interactiva disponible
en /docs (Swagger) y /redoc.

Ejecutar en local:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import config
from .esquemas import (
    ContenidoEntrada,
    EstadoSalud,
    InfoModelo,
    LoteEntrada,
    RespuestaContenido,
)
from .modelo import servicio


@asynccontextmanager
async def ciclo_vida(app: FastAPI):
    """Carga el modelo una sola vez al arrancar la API."""
    servicio.cargar()
    print(f"[TechMind] Modelo cargado desde: {servicio.fuente_artefactos}")
    yield
    # (nada que liberar al apagar)


app = FastAPI(
    title="TechMind API",
    description=(
        "Organización inteligente de conocimiento técnico: clasificación temática, "
        "extracción de palabras clave y recomendación de contenidos relacionados."
    ),
    version=__version__,
    lifespan=ciclo_vida,
)

# CORS abierto para que el dashboard (u otras apps) puedan consumir la API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _asegurar_modelo() -> None:
    if not servicio.cargado:
        raise HTTPException(status_code=503, detail="El modelo aún no está cargado.")


# ---------------------------------------------------------------- endpoints
@app.get("/salud", response_model=EstadoSalud, tags=["Estado"])
def salud() -> EstadoSalud:
    """Comprueba que el servicio está vivo y si el modelo está cargado."""
    return EstadoSalud(
        estado="ok",
        modelo_cargado=servicio.cargado,
        version_api=__version__,
    )


@app.get("/info", response_model=InfoModelo, tags=["Estado"])
def info() -> InfoModelo:
    """Devuelve los metadatos del modelo (algoritmo, categorías, métricas)."""
    _asegurar_modelo()
    m = servicio.metadata
    return InfoModelo(
        nombre_modelo=m.get("nombre_modelo", "TechMind"),
        version=m.get("version", __version__),
        algoritmo=m.get("algoritmo", "TF-IDF + Regresión Logística"),
        categorias=m.get("categorias", []),
        n_documentos_entrenamiento=m.get("n_documentos_entrenamiento", 0),
        metricas=m.get("metricas", {}),
        fuente_artefactos=servicio.fuente_artefactos,
    )


@app.get("/categorias", tags=["Estado"])
def categorias() -> dict:
    """Lista las categorías temáticas que el modelo puede predecir."""
    _asegurar_modelo()
    return {"categorias": servicio.metadata.get("categorias", [])}


@app.post("/contenido", response_model=RespuestaContenido, tags=["Procesamiento"])
def procesar_contenido(entrada: ContenidoEntrada) -> RespuestaContenido:
    """Procesa un contenido técnico y devuelve categoría, palabras clave y recomendaciones.

    Este es el endpoint principal del MVP.
    """
    _asegurar_modelo()
    resultado = servicio.procesar(entrada.titulo, entrada.texto)
    return RespuestaContenido(**resultado)


@app.post("/contenido/lote", response_model=list[RespuestaContenido], tags=["Procesamiento"])
def procesar_lote(lote: LoteEntrada) -> list[RespuestaContenido]:
    """Procesa varios contenidos en una sola petición (JSON)."""
    _asegurar_modelo()
    return [
        RespuestaContenido(**servicio.procesar(c.titulo, c.texto))
        for c in lote.contenidos
    ]


@app.post("/contenido/lote-csv", response_model=list[RespuestaContenido], tags=["Procesamiento"])
async def procesar_lote_csv(archivo: UploadFile = File(...)) -> list[RespuestaContenido]:
    """Procesa un CSV con columnas 'titulo' y 'texto' (recurso opcional del reto)."""
    _asegurar_modelo()

    if not archivo.filename or not archivo.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Se espera un archivo .csv")

    contenido_bytes = await archivo.read()
    try:
        texto = contenido_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="El CSV debe estar codificado en UTF-8.")

    lector = csv.DictReader(io.StringIO(texto))
    columnas = set(lector.fieldnames or [])
    if "texto" not in columnas:
        raise HTTPException(
            status_code=400,
            detail="El CSV debe incluir al menos la columna 'texto' (y opcionalmente 'titulo').",
        )

    resultados = []
    for fila in lector:
        titulo = (fila.get("titulo") or "").strip()
        texto_fila = (fila.get("texto") or "").strip()
        if not texto_fila:
            continue
        resultados.append(RespuestaContenido(**servicio.procesar(titulo, texto_fila)))

    if not resultados:
        raise HTTPException(status_code=400, detail="El CSV no contenía filas válidas.")
    return resultados


@app.get("/", include_in_schema=False)
def raiz():
    """Redirige a la interfaz web (dashboard)."""
    return RedirectResponse(url="/app/")


# Sirve el dashboard estático en /app  (si la carpeta existe)
try:
    app.mount("/app", StaticFiles(directory=str(config.dir_modelo.parent / "dashboard"), html=True), name="dashboard")
except Exception:  # pragma: no cover
    pass
