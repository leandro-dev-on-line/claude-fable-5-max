"""
Esquemas de datos (Pydantic v2) para validar entradas y estructurar salidas.

La validación de entrada y el manejo de errores de formato quedan cubiertos por
Pydantic: si el cuerpo de la petición no cumple estas reglas, FastAPI responde
automáticamente con un 422 y un detalle del error.
"""

from typing import Dict, List

from pydantic import BaseModel, Field, field_validator


class ContenidoEntrada(BaseModel):
    """Contenido técnico a procesar."""

    titulo: str = Field(
        default="",
        max_length=300,
        description="Título del contenido (opcional pero recomendado).",
    )
    texto: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="Cuerpo del contenido técnico a clasificar.",
    )

    @field_validator("texto")
    @classmethod
    def texto_no_vacio(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("El campo 'texto' no puede estar vacío.")
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "titulo": "Introducción a Spring Boot",
                    "texto": "En este contenido se presentan los conceptos básicos "
                             "para la creación de APIs REST utilizando Java y Spring Boot.",
                }
            ]
        }
    }


class LoteEntrada(BaseModel):
    """Lote de contenidos para procesamiento por lotes."""

    contenidos: List[ContenidoEntrada] = Field(..., min_length=1, max_length=500)


class Recomendacion(BaseModel):
    """Contenido relacionado sugerido por similitud textual."""

    titulo: str
    categoria: str
    resumen: str
    similitud: float = Field(..., ge=0.0, le=1.0)


class RespuestaContenido(BaseModel):
    """Resultado del procesamiento de un contenido."""

    titulo: str
    categoria: str = Field(..., description="Categoría temática predicha.")
    probabilidad: float = Field(..., ge=0.0, le=1.0,
                                description="Confianza del modelo en la categoría.")
    informacion_adicional: List[str] = Field(
        ..., description="Palabras clave extraídas del contenido (TF-IDF)."
    )
    probabilidades: Dict[str, float] = Field(
        ..., description="Probabilidad estimada para cada categoría."
    )
    recomendaciones: List[Recomendacion] = Field(
        default_factory=list, description="Contenidos relacionados de la base de conocimiento."
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "titulo": "Introducción a Spring Boot",
                    "categoria": "Backend",
                    "probabilidad": 0.89,
                    "informacion_adicional": ["Java", "Spring Boot", "API REST"],
                    "probabilidades": {"Backend": 0.89, "Frontend": 0.04},
                    "recomendaciones": [
                        {
                            "titulo": "Guía de APIs REST",
                            "categoria": "Backend",
                            "resumen": "Cómo estructurar endpoints REST...",
                            "similitud": 0.72,
                        }
                    ],
                }
            ]
        }
    }


class InfoModelo(BaseModel):
    """Metadatos del modelo cargado."""

    nombre_modelo: str
    version: str
    algoritmo: str
    categorias: List[str]
    n_documentos_entrenamiento: int
    metricas: dict
    fuente_artefactos: str = Field(..., description="'OCI Object Storage' o 'local'.")


class EstadoSalud(BaseModel):
    """Respuesta del endpoint de salud."""

    estado: str
    modelo_cargado: bool
    version_api: str
