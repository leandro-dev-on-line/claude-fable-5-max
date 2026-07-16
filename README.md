# TechMind — Organización Inteligente del Conocimiento Técnico

TechMind recibe contenido técnico (documentación, apuntes, artículos, cursos, tutoriales) y lo organiza automáticamente usando Ciencia de Datos. Para cada contenido devuelve, en formato JSON:

- su **categoría temática** (Backend, Frontend, Ciencia de Datos, DevOps y Cloud, Bases de Datos, Seguridad, Mobile),
- las **palabras clave** más relevantes,
- **contenidos relacionados** de la base de conocimiento (por similitud textual).

El modelo es un pipeline **TF-IDF + Regresión Logística** entrenado con scikit-learn, servido a través de una **API REST con FastAPI**, con integración a **OCI Object Storage** para almacenar y distribuir los artefactos del modelo.

---

## Índice

- [Qué hace](#qué-hace)
- [Arquitectura](#arquitectura)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Dependencias](#dependencias)
- [Cómo ejecutar](#cómo-ejecutar)
- [Uso de la API](#uso-de-la-api)
- [Versión web (navegador)](#versión-web-navegador)
- [Integración con OCI](#integración-con-oci)
- [El modelo de Ciencia de Datos](#el-modelo-de-ciencia-de-datos)
- [Pruebas](#pruebas)
- [Limitaciones y próximos pasos](#limitaciones-y-próximos-pasos)

---

## Qué hace

| Capacidad | Técnica | Endpoint / lugar |
|---|---|---|
| Clasificación temática | TF-IDF + Regresión Logística | `POST /contenido` → `categoria`, `probabilidad`, `probabilidades` |
| Extracción de palabras clave | Términos con mayor peso TF-IDF | `POST /contenido` → `informacion_adicional` |
| Recomendación de contenidos | Similitud del coseno sobre el corpus | `POST /contenido` → `recomendaciones` |
| Procesamiento por lotes | JSON o archivo CSV | `POST /contenido/lote`, `POST /contenido/lote-csv` |
| Interfaz de consulta | Dashboard web | servido en `/app/` |

---

## Arquitectura

```mermaid
flowchart LR
    subgraph Cliente
        UI[Dashboard web] 
        EXT[Otras apps]
    end
    subgraph API[API REST - FastAPI]
        EP[/POST /contenido/]
        SVC[Servicio de inferencia]
    end
    subgraph Modelo[Artefactos del modelo]
        M[modelo_techmind.joblib]
        C[corpus.joblib]
        MD[metadata.json]
    end
    OCI[(OCI Object Storage)]

    UI --> EP
    EXT --> EP
    EP --> SVC
    SVC --> M
    SVC --> C
    OCI -. descarga al arrancar .-> Modelo
    Notebook[Notebook de Ciencia de Datos] -- entrena y serializa --> Modelo
    Notebook -. sube artefactos .-> OCI
```

**Flujo:** el notebook entrena el modelo y guarda los artefactos; opcionalmente se suben a OCI Object Storage. Al arrancar, la API carga el modelo (desde OCI si está configurado, o del disco local) y lo mantiene en memoria. Cada petición a `POST /contenido` limpia el texto, lo clasifica, extrae palabras clave y busca contenidos relacionados.

La limpieza de texto está centralizada en `api/procesamiento_texto.py` y la usan **tanto el entrenamiento como la API**, de modo que el texto se procesa igual en ambos lados.

---

## Estructura del proyecto

```
techmind/
├── data/
│   ├── generar_dataset.py      # genera el dataset (con ruido para el EDA)
│   └── contenidos.csv          # base de contenidos técnicos (español)
├── notebook/
│   └── techmind_ds.ipynb       # notebook de Ciencia de Datos (EDA → modelo)
├── modelo/                     # artefactos generados por el entrenamiento
│   ├── modelo_techmind.joblib
│   ├── corpus.joblib
│   └── metadata.json
├── api/
│   ├── main.py                 # aplicación FastAPI y endpoints
│   ├── modelo.py               # inferencia: clasificación, keywords, recomendación
│   ├── esquemas.py             # validación de entrada/salida (Pydantic)
│   ├── procesamiento_texto.py  # limpieza de texto en español (compartida)
│   ├── oci_storage.py          # integración con OCI Object Storage
│   └── config.py               # configuración por variables de entorno
├── dashboard/
│   ├── index.html              # interfaz web (consume la API)
│   └── techmind_web.html       # versión autónoma (corre en el navegador, sin servidor)
├── web/                        # tooling de la versión de navegador
│   ├── exportar_modelo.py      # exporta el modelo a modelo_web.json
│   ├── construir_web.py        # ensambla techmind_web.html
│   └── motor.js                # motor de inferencia en JavaScript
├── ejemplos/
│   ├── ejemplos_uso.py         # llama a la API (3+ ejemplos)
│   ├── peticiones.http         # peticiones listas para REST Client
│   └── contenidos_ejemplo.csv  # CSV de ejemplo para el lote
├── tests/
│   └── test_api.py             # pruebas automatizadas (pytest)
├── entrenar.py                 # entrena y serializa el modelo (script)
├── subir_modelo_oci.py         # sube los artefactos a OCI (opcional)
├── requirements.txt            # dependencias de la API
├── requirements-notebook.txt   # + dependencias del notebook
├── requirements-oci.txt        # + SDK de OCI
├── Dockerfile
└── docker-compose.yml
```

---

## Dependencias

Verificadas con **Python 3.12**. Versiones principales:

| Paquete | Versión |
|---|---|
| pandas | 3.0.2 |
| numpy | 2.4.4 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| fastapi | 0.139.0 |
| uvicorn | 0.51.0 |
| pydantic | 2.13.4 |
| python-multipart | 0.0.32 |
| python-dotenv | 1.2.2 |

El notebook añade `matplotlib`, `seaborn`, `nbconvert`, `ipykernel` y `jupyterlab` (ver `requirements-notebook.txt`). La integración con OCI añade `oci` (ver `requirements-oci.txt`).

---

## Cómo ejecutar

### 1. Instalar dependencias

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Entrenar el modelo

Genera el dataset (si no existe) y entrena el modelo, dejando los artefactos en `modelo/`:

```bash
python data/generar_dataset.py   # crea data/contenidos.csv
python entrenar.py               # entrena y serializa el modelo
```

### 3. Levantar la API

```bash
uvicorn api.main:app --reload --port 8000
```

- Documentación interactiva (Swagger): <http://localhost:8000/docs>
- Dashboard web: <http://localhost:8000/app/>

### 4. Probar con ejemplos

En otra terminal, con la API en marcha:

```bash
python ejemplos/ejemplos_uso.py
```

### 5. Con Docker (opcional)

```bash
docker compose up --build
# API en http://localhost:8000
```

---

## Uso de la API

### Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/salud` | Estado del servicio y si el modelo está cargado |
| GET | `/info` | Metadatos del modelo (algoritmo, categorías, métricas) |
| GET | `/categorias` | Categorías que el modelo puede predecir |
| POST | `/contenido` | **Procesa un contenido** (endpoint principal) |
| POST | `/contenido/lote` | Procesa varios contenidos (JSON) |
| POST | `/contenido/lote-csv` | Procesa un CSV con columnas `titulo`, `texto` |

### Ejemplo 1 — Backend

**Petición**

```bash
curl -X POST http://localhost:8000/contenido \
  -H "Content-Type: application/json" \
  -d '{
    "titulo": "Introducción a Spring Boot",
    "texto": "En este contenido se presentan los conceptos básicos para la creación de APIs REST utilizando Java y Spring Boot."
  }'
```

**Respuesta**

```json
{
  "titulo": "Introducción a Spring Boot",
  "categoria": "Backend",
  "probabilidad": 0.3793,
  "informacion_adicional": ["Spring Boot", "APIs REST"],
  "probabilidades": {
    "Backend": 0.3793,
    "Frontend": 0.113,
    "Mobile": 0.1122,
    "Ciencia de Datos": 0.1023,
    "Seguridad": 0.1023,
    "DevOps y Cloud": 0.0958,
    "Bases de Datos": 0.0951
  },
  "recomendaciones": [
    {
      "titulo": "Proteger endpoints REST con JWT en Spring Boot",
      "categoria": "Backend",
      "resumen": "Cómo asegurar una API REST en Spring Boot mediante tokens JWT...",
      "similitud": 0.454
    }
  ]
}
```

### Ejemplo 2 — Ciencia de Datos

**Petición**

```bash
curl -X POST http://localhost:8000/contenido \
  -H "Content-Type: application/json" \
  -d '{
    "titulo": "Clustering con K-Means",
    "texto": "Tutorial de agrupamiento no supervisado usando scikit-learn y pandas para segmentar datos en grupos similares."
  }'
```

**Respuesta (resumida)**

```json
{
  "categoria": "Ciencia de Datos",
  "probabilidad": 0.4011,
  "informacion_adicional": ["scikit-learn", "agrupamiento", "pandas", "datos"],
  "recomendaciones": [
    { "titulo": "Guía de agrupamiento con K-Means", "categoria": "Ciencia de Datos", "similitud": 0.42 }
  ]
}
```

### Ejemplo 3 — DevOps y Cloud

**Petición**

```bash
curl -X POST http://localhost:8000/contenido \
  -H "Content-Type: application/json" \
  -d '{
    "titulo": "Despliegue con Docker y Kubernetes",
    "texto": "Empaquetar una API en una imagen Docker y orquestar su despliegue con Kubernetes y escalado automático."
  }'
```

**Respuesta (resumida)**

```json
{
  "categoria": "DevOps y Cloud",
  "probabilidad": 0.3799,
  "informacion_adicional": ["Docker", "Kubernetes", "Despliegue", "imagen"],
  "recomendaciones": [
    { "titulo": "Desplegar una API FastAPI con Docker y Kubernetes", "categoria": "DevOps y Cloud", "similitud": 0.82 }
  ]
}
```

### Procesamiento por lotes con CSV

```bash
curl -X POST http://localhost:8000/contenido/lote-csv \
  -F "archivo=@ejemplos/contenidos_ejemplo.csv"
```

### Validación y errores

- Si falta `texto` o está vacío → **422** con el detalle del error (validación de Pydantic).
- CSV sin columna `texto` → **400** con un mensaje explicativo.
- Modelo no cargado → **503**.

---

---

## Versión web (navegador)

Además de la API, el proyecto incluye una página **autónoma que corre entera en el navegador, sin servidor**: `dashboard/techmind_web.html`. Basta con abrirla (doble clic) para clasificar contenido, ver palabras clave, la distribución por categoría, contenidos relacionados y el JSON de respuesta.

**Cómo funciona.** El modelo entrenado se exporta a `web/modelo_web.json` (vocabulario, pesos IDF, coeficientes de la Regresión Logística y el corpus) y un motor en JavaScript (`web/motor.js`) reproduce el mismo pipeline: TF-IDF sublineal con normalización L2, softmax de la Regresión Logística y recomendación por similitud del coseno. Las predicciones **coinciden con las de la API** (verificado hasta precisión de máquina, ~1e-16).

**Regenerar la página** tras reentrenar el modelo:

```bash
python web/exportar_modelo.py    # crea web/modelo_web.json
python web/construir_web.py      # crea dashboard/techmind_web.html
```

**Publicarla en la web.** Al ser un único archivo estático, se puede alojar en cualquier hosting estático (GitHub Pages, Netlify, etc.). Con **OCI Object Storage** como sitio web estático:

```bash
# 1) Sube el archivo al bucket
oci os object put --bucket-name techmind-web --file dashboard/techmind_web.html --name index.html

# 2) Habilita el acceso público de lectura al bucket y accede a la URL del objeto:
# https://objectstorage.<region>.oraclecloud.com/n/<namespace>/b/techmind-web/o/index.html
```

> La página de navegador es una demo lista para compartir. Para procesamiento en lote, integración con otras aplicaciones o persistencia, se usa la API REST descrita arriba.

---

## Integración con OCI

TechMind usa **OCI Object Storage** para almacenar y distribuir los artefactos del modelo. Esto desacopla el entrenamiento del despliegue: el modelo se entrena una vez, se sube al bucket y cualquier instancia de la API lo descarga al arrancar.

### Configuración

1. Instala el SDK: `pip install -r requirements-oci.txt`
2. Configura credenciales de OCI en `~/.oci/config` (o usa *Instance Principals* si la API corre en **OCI Compute**).
3. Copia `.env.example` a `.env` y ajusta:

```env
USAR_OCI=true
OCI_NAMESPACE=tu_namespace
OCI_BUCKET=techmind-modelos
OCI_REGION=us-ashburn-1
OCI_PREFIJO=techmind/modelo/
```

### Subir el modelo al bucket

```bash
python subir_modelo_oci.py
```

### Consumo por la API

Con `USAR_OCI=true`, la API descarga `modelo_techmind.joblib`, `corpus.joblib` y `metadata.json` desde el bucket al iniciar. El endpoint `GET /info` indica en `fuente_artefactos` si el modelo se cargó desde `OCI Object Storage` o de forma `local`.

> La autenticación (por archivo de config o Instance Principals) y la lógica de descarga/subida están en `api/oci_storage.py`. Para ejecutar contra OCI se necesitan credenciales válidas y conectividad hacia OCI; sin ellas, la API funciona con los artefactos locales.

**Otros servicios de OCI compatibles con esta arquitectura:** OCI Compute (alojar la API), OCI Functions (procesamiento por lotes bajo demanda) y una base de datos gestionada para persistir resultados.

---

## El modelo de Ciencia de Datos

### Dataset

El equipo construyó su propia base de contenidos técnicos en español (`data/generar_dataset.py`), combinando plantillas de redacción con vocabulario técnico real de cada categoría, más un conjunto de **contenidos "de frontera"** hechos a mano que mezclan dos categorías (por ejemplo, *"Proteger endpoints REST con JWT en Spring Boot"*) para introducir ambigüedad realista. El generador inyecta ruido a propósito (duplicados, HTML, URLs, espacios) para que la limpieza en el notebook tenga trabajo real.

Tras la limpieza: **246 documentos** en **7 categorías** balanceadas.

### Modelo y métricas

- **Vectorización:** TF-IDF con unigramas y bigramas y *stopwords* en español.
- **Clasificador:** Regresión Logística (`class_weight="balanced"`).
- **Métrica principal:** F1-score macro.

| Métrica | Valor |
|---|---|
| Accuracy (test) | 0.96 |
| F1-macro (test) | 0.96 |
| F1-macro (validación cruzada, 5 folds) | 0.968 ± 0.016 |

La confusión se concentra entre categorías que comparten vocabulario (por ejemplo *Backend* y *Seguridad*), como cabe esperar en contenido técnico real.

### Notebook

`notebook/techmind_ds.ipynb` cubre el flujo completo: EDA (distribución de clases, longitudes, calidad de datos), limpieza de texto, transformación TF-IDF, entrenamiento, evaluación con matriz de confusión y validación cruzada, explicabilidad (términos más influyentes por categoría), demostraciones de palabras clave y recomendación, y la serialización de los artefactos.

---

## Pruebas

```bash
pip install pytest
pytest -v
```

Cubren el estado del servicio, la clasificación en varias categorías, la validación de entrada, el procesamiento por lotes y la carga de CSV.

---

## Limitaciones y próximos pasos

- El dataset es construido por el equipo y relativamente separable; con datos reales y más volumen, las métricas bajarían y convendría ampliar el corpus.
- Se podría incorporar **búsqueda semántica con *embeddings*** y **agrupamiento (K-Means)** para organizar la base de conocimiento de forma totalmente automática.
- Persistir los resultados en una base de datos y añadir autenticación a la API para un entorno de producción.
