"""
Sube los artefactos del modelo a OCI Object Storage.

Paso opcional de MLOps: tras entrenar el modelo (python entrenar.py), este script
lo publica en un bucket de OCI para que la API lo consuma al arrancar
(cuando USAR_OCI=true).

Requisitos:
  - pip install -r requirements-oci.txt
  - Configurar OCI_* en el archivo .env (y credenciales en ~/.oci/config)

Uso:
    python subir_modelo_oci.py
"""

import sys
from pathlib import Path

from api.config import config
from api import oci_storage

RAIZ = Path(__file__).resolve().parent


def main():
    if not config.oci_bucket:
        print("Falta configurar OCI_BUCKET en el archivo .env.")
        sys.exit(1)

    dir_modelo = config.dir_modelo
    if not (dir_modelo / config.nombre_modelo).exists():
        print(f"No se encontró el modelo en {dir_modelo}. Ejecuta primero 'python entrenar.py'.")
        sys.exit(1)

    print(f"Subiendo artefactos de {dir_modelo} al bucket '{config.oci_bucket}' "
          f"(prefijo '{config.oci_prefijo}')...")
    subidos = oci_storage.subir_artefactos(dir_modelo)
    for obj in subidos:
        print(f"  OK  {obj}")
    print("Listo.")


if __name__ == "__main__":
    main()
