"""
Ejemplos de uso de la API de TechMind (sin dependencias externas).

Levanta la API en otra terminal:
    uvicorn api.main:app --port 8000

Y luego ejecuta:
    python ejemplos/ejemplos_uso.py
"""

import json
import urllib.request

BASE = "http://localhost:8000"

EJEMPLOS = [
    {
        "titulo": "Introducción a Spring Boot",
        "texto": "En este contenido se presentan los conceptos básicos para la "
                 "creación de APIs REST utilizando Java y Spring Boot.",
    },
    {
        "titulo": "Clustering con K-Means",
        "texto": "Tutorial de agrupamiento no supervisado usando scikit-learn y "
                 "pandas para segmentar datos en grupos similares.",
    },
    {
        "titulo": "Diseño responsive con Tailwind",
        "texto": "Cómo construir interfaces adaptables en React aplicando "
                 "utilidades de Tailwind CSS y flexbox.",
    },
    {
        "titulo": "Despliegue con Docker y Kubernetes",
        "texto": "Empaquetar una API en una imagen Docker y orquestar su "
                 "despliegue con Kubernetes y escalado automático.",
    },
]


def post_json(ruta: str, payload: dict) -> dict:
    datos = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE + ruta, data=datos, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    print("=== POST /contenido (un ejemplo a la vez) ===\n")
    for ej in EJEMPLOS:
        resultado = post_json("/contenido", ej)
        print(f"Título:     {ej['titulo']}")
        print(f"  Categoría:      {resultado['categoria']}  "
              f"(prob. {resultado['probabilidad']:.2f})")
        print(f"  Palabras clave: {', '.join(resultado['informacion_adicional'])}")
        if resultado["recomendaciones"]:
            top = resultado["recomendaciones"][0]
            print(f"  Relacionado:    {top['titulo']}  "
                  f"(similitud {top['similitud']:.2f})")
        print()

    print("=== POST /contenido/lote (varios de una vez) ===\n")
    lote = post_json("/contenido/lote", {"contenidos": EJEMPLOS[:2]})
    for r in lote:
        print(f"  {r['categoria']:<18} <- {r['titulo']}")


if __name__ == "__main__":
    main()
