"""
Integración con Oracle Cloud Infrastructure (OCI) Object Storage.

Este módulo permite que la API obtenga los artefactos del modelo
(modelo_techmind.joblib, corpus.joblib, metadata.json) desde un bucket de OCI
Object Storage en lugar de leerlos del disco local. También ofrece una función
para SUBIR los artefactos tras el entrenamiento.

Autenticación soportada (en este orden):
  1. Archivo de configuración ~/.oci/config  (desarrollo local)
  2. Instance Principals                      (cuando la app corre en OCI Compute)

Notas importantes:
  - El SDK `oci` se importa de forma diferida: la API arranca aunque el SDK no
    esté instalado, y solo se exige cuando USAR_OCI=true.
  - Para ejecutar de verdad contra OCI se necesitan credenciales válidas y
    conectividad de red hacia OCI. Sin eso, la API usa los artefactos locales.

Servicio de OCI utilizado en este proyecto: Object Storage (obligatorio del reto).
Otros servicios sugeridos y compatibles con esta arquitectura: OCI Compute
(alojar la API), OCI Functions (procesamiento por lotes) y una base de datos
gestionada para persistencia opcional.
"""

from __future__ import annotations

import os
from pathlib import Path

from .config import config


def _importar_oci():
    """Importa el SDK de OCI o lanza un error claro si no está disponible."""
    try:
        import oci  # noqa: WPS433
        return oci
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "El SDK de OCI no está instalado. Instálalo con 'pip install oci' "
            "o desactiva la integración con USAR_OCI=false."
        ) from exc


def _crear_cliente():
    """Crea el cliente de Object Storage y resuelve el namespace.

    Intenta primero el archivo de configuración; si no existe, prueba con
    Instance Principals (típico al ejecutarse dentro de OCI Compute).
    """
    oci = _importar_oci()

    ruta_config = os.path.expanduser(config.oci_config_path)
    if os.path.exists(ruta_config):
        oci_cfg = oci.config.from_file(ruta_config, config.oci_config_profile)
        cliente = oci.object_storage.ObjectStorageClient(oci_cfg)
    else:
        # Autenticación por Instance Principals (sin archivo de credenciales)
        signer = oci.auth.signers.InstancePrincipalsSecurityTokenSigner()
        cliente = oci.object_storage.ObjectStorageClient(config={}, signer=signer)

    namespace = config.oci_namespace or cliente.get_namespace().data
    return cliente, namespace


def disponible() -> bool:
    """Indica si la integración con OCI está configurada y activada."""
    if not config.usar_oci:
        return False
    if not config.oci_bucket:
        return False
    try:
        _importar_oci()
        return True
    except RuntimeError:
        return False


def descargar_artefactos(dir_destino: Path) -> list[str]:
    """Descarga los artefactos del modelo desde el bucket a `dir_destino`.

    Devuelve la lista de archivos descargados.
    """
    cliente, namespace = _crear_cliente()
    dir_destino.mkdir(parents=True, exist_ok=True)

    nombres = [config.nombre_modelo, config.nombre_corpus, config.nombre_metadata]
    descargados = []
    for nombre in nombres:
        objeto = f"{config.oci_prefijo}{nombre}"
        respuesta = cliente.get_object(namespace, config.oci_bucket, objeto)
        destino = dir_destino / nombre
        with open(destino, "wb") as fh:
            for bloque in respuesta.data.raw.stream(1024 * 1024, decode_content=False):
                fh.write(bloque)
        descargados.append(str(destino))
    return descargados


def subir_artefactos(dir_origen: Path) -> list[str]:
    """Sube los artefactos del modelo desde `dir_origen` al bucket de OCI.

    Útil como paso final del entrenamiento (MLOps sencillo). Devuelve la lista
    de nombres de objeto creados en el bucket.
    """
    cliente, namespace = _crear_cliente()

    nombres = [config.nombre_modelo, config.nombre_corpus, config.nombre_metadata]
    subidos = []
    for nombre in nombres:
        origen = dir_origen / nombre
        if not origen.exists():
            continue
        objeto = f"{config.oci_prefijo}{nombre}"
        with open(origen, "rb") as fh:
            cliente.put_object(namespace, config.oci_bucket, objeto, fh)
        subidos.append(objeto)
    return subidos
