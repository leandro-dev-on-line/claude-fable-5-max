"""
Configuración de TechMind mediante variables de entorno.

Se apoya en un archivo .env opcional (ver .env.example). Todo tiene valores por
defecto sensatos para poder ejecutar en local sin configurar nada. La integración
con OCI se activa poniendo USAR_OCI=true y rellenando las variables OCI_*.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Carga el .env si existe (no falla si no está)
load_dotenv()

RAIZ = Path(__file__).resolve().parent.parent


def _bool(nombre: str, por_defecto: bool = False) -> bool:
    valor = os.getenv(nombre)
    if valor is None:
        return por_defecto
    return valor.strip().lower() in {"1", "true", "yes", "si", "sí", "on"}


@dataclass
class Configuracion:
    # Rutas locales de los artefactos del modelo
    dir_modelo: Path = field(default_factory=lambda: Path(os.getenv("MODELO_DIR", str(RAIZ / "modelo"))))

    # --- Integración con OCI Object Storage ---
    usar_oci: bool = field(default_factory=lambda: _bool("USAR_OCI", False))
    oci_namespace: str | None = field(default_factory=lambda: os.getenv("OCI_NAMESPACE"))
    oci_bucket: str | None = field(default_factory=lambda: os.getenv("OCI_BUCKET"))
    oci_region: str | None = field(default_factory=lambda: os.getenv("OCI_REGION"))
    oci_prefijo: str = field(default_factory=lambda: os.getenv("OCI_PREFIJO", "techmind/modelo/"))
    oci_config_path: str = field(default_factory=lambda: os.getenv("OCI_CONFIG_PATH", "~/.oci/config"))
    oci_config_profile: str = field(default_factory=lambda: os.getenv("OCI_CONFIG_PROFILE", "DEFAULT"))

    # Parámetros de negocio
    top_palabras_clave: int = field(default_factory=lambda: int(os.getenv("TOP_PALABRAS_CLAVE", "5")))
    top_recomendaciones: int = field(default_factory=lambda: int(os.getenv("TOP_RECOMENDACIONES", "3")))

    @property
    def nombre_modelo(self) -> str:
        return "modelo_techmind.joblib"

    @property
    def nombre_corpus(self) -> str:
        return "corpus.joblib"

    @property
    def nombre_metadata(self) -> str:
        return "metadata.json"


config = Configuracion()
