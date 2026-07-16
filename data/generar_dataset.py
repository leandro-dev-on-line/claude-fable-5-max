"""
Generador del dataset base de TechMind.

Cada equipo del hackathon debe construir su propia base de contenidos. Aquí la
producimos nosotros de forma programática y reproducible (semilla fija),
combinando plantillas de redacción con vocabulario técnico real por categoría.

De forma deliberada inyectamos "ruido" (duplicados, espacios sobrantes,
etiquetas HTML, URLs, mayúsculas inconsistentes) para que el paso de limpieza
del notebook de Ciencia de Datos tenga trabajo real y no sea decorativo.

Salida: data/contenidos.csv  ->  columnas [id, titulo, texto, categoria]
"""

import csv
import random
from pathlib import Path

SEMILLA = 42
random.seed(SEMILLA)

# ---------------------------------------------------------------------------
# Vocabulario técnico por categoría
# ---------------------------------------------------------------------------
CATEGORIAS = {
    "Backend": {
        "temas": [
            "APIs REST", "microservicios", "autenticación con JWT", "middleware",
            "inyección de dependencias", "colas de mensajes", "programación asíncrona",
            "manejo de errores", "validación de datos de entrada", "controladores y servicios",
            "GraphQL", "webhooks", "rate limiting", "pruebas de integración",
        ],
        "herramientas": [
            "Spring Boot", "Node.js", "Express", "FastAPI", "Django", "Flask",
            ".NET", "Go", "Laravel", "NestJS", "RabbitMQ", "Kafka",
        ],
        "objetivos": [
            "exponer servicios de negocio", "escalar la aplicación",
            "estructurar un backend mantenible", "integrar sistemas externos",
            "procesar peticiones concurrentes",
        ],
    },
    "Frontend": {
        "temas": [
            "componentes reutilizables", "manejo de estado", "hooks", "renderizado condicional",
            "diseño responsive", "accesibilidad web", "enrutamiento del lado del cliente",
            "consumo de APIs", "formularios controlados", "optimización de rendimiento",
            "animaciones", "manipulación del DOM", "gestión de temas oscuro y claro",
        ],
        "herramientas": [
            "React", "Vue", "Angular", "Svelte", "Next.js", "TypeScript",
            "Tailwind CSS", "Vite", "Redux", "CSS Grid", "Flexbox",
        ],
        "objetivos": [
            "construir interfaces interactivas", "mejorar la experiencia de usuario",
            "crear una SPA moderna", "reducir el tiempo de carga",
            "mantener un diseño consistente",
        ],
    },
    "Ciencia de Datos": {
        "temas": [
            "análisis exploratorio de datos", "limpieza de datos", "ingeniería de características",
            "clasificación supervisada", "regresión", "agrupamiento con K-Means",
            "procesamiento de lenguaje natural", "vectorización TF-IDF", "redes neuronales",
            "validación cruzada", "métricas de evaluación", "reducción de dimensionalidad",
            "árboles de decisión", "detección de anomalías",
        ],
        "herramientas": [
            "pandas", "scikit-learn", "NumPy", "TensorFlow", "PyTorch",
            "Matplotlib", "Seaborn", "Jupyter", "spaCy", "XGBoost",
        ],
        "objetivos": [
            "entrenar un modelo predictivo", "extraer conocimiento de los datos",
            "evaluar el desempeño del modelo", "preparar los datos para modelado",
            "descubrir patrones en el conjunto de datos",
        ],
    },
    "DevOps y Cloud": {
        "temas": [
            "integración y entrega continua", "contenedores", "orquestación",
            "infraestructura como código", "monitoreo y observabilidad", "pipelines de despliegue",
            "escalado automático", "balanceo de carga", "gestión de secretos",
            "despliegue en la nube", "automatización de infraestructura",
        ],
        "herramientas": [
            "Docker", "Kubernetes", "Terraform", "Ansible", "Jenkins",
            "GitHub Actions", "Prometheus", "Grafana", "AWS", "Azure",
            "Oracle Cloud Infrastructure", "GitLab CI",
        ],
        "objetivos": [
            "automatizar el despliegue", "garantizar alta disponibilidad",
            "reducir el tiempo de entrega", "gestionar la infraestructura de forma reproducible",
            "monitorear los servicios en producción",
        ],
    },
    "Bases de Datos": {
        "temas": [
            "modelado de datos", "normalización", "índices", "optimización de consultas",
            "transacciones y ACID", "consultas con JOIN", "procedimientos almacenados",
            "replicación", "particionamiento", "respaldo y recuperación",
            "esquemas de datos", "consistencia de datos",
        ],
        "herramientas": [
            "PostgreSQL", "MySQL", "MongoDB", "Redis", "Oracle Database",
            "SQL Server", "SQLite", "Cassandra", "MariaDB",
        ],
        "objetivos": [
            "mejorar el rendimiento de las consultas", "garantizar la integridad de los datos",
            "diseñar un esquema eficiente", "escalar el almacenamiento",
            "asegurar la disponibilidad de la información",
        ],
    },
    "Seguridad": {
        "temas": [
            "cifrado de datos", "autenticación y autorización", "prevención de inyección SQL",
            "protección contra XSS", "manejo seguro de tokens", "criptografía aplicada",
            "hashing de contraseñas", "pruebas de penetración", "gestión de certificados",
            "seguridad de APIs", "vulnerabilidades OWASP", "control de acceso",
        ],
        "herramientas": [
            "OAuth 2.0", "JWT", "TLS", "HTTPS", "bcrypt", "OpenSSL",
            "OWASP ZAP", "Vault", "Keycloak",
        ],
        "objetivos": [
            "proteger la información sensible", "evitar accesos no autorizados",
            "mitigar vulnerabilidades comunes", "asegurar la comunicación entre servicios",
            "cumplir buenas prácticas de seguridad",
        ],
    },
    "Mobile": {
        "temas": [
            "ciclo de vida de actividades", "interfaces móviles", "notificaciones push",
            "almacenamiento local", "gestión de permisos", "navegación entre pantallas",
            "consumo de APIs desde el móvil", "publicación en tiendas de aplicaciones",
            "diseño de UI declarativa", "manejo de estado en apps móviles",
        ],
        "herramientas": [
            "Android", "iOS", "Kotlin", "Swift", "Flutter", "React Native",
            "Jetpack Compose", "SwiftUI",
        ],
        "objetivos": [
            "desarrollar una aplicación móvil", "mejorar la experiencia en el dispositivo",
            "publicar la app en la tienda", "optimizar el consumo de batería",
            "crear una interfaz nativa fluida",
        ],
    },
}

# ---------------------------------------------------------------------------
# Plantillas de redacción
# ---------------------------------------------------------------------------
TIPOS = ["artículo", "tutorial", "curso", "documentación", "anotación de estudio",
         "guía práctica", "material de referencia", "video"]

PLANTILLAS_TEXTO = [
    "En este {tipo} se explican los conceptos de {tema} utilizando {herr}, con el fin de {obj}.",
    "Guía sobre {tema} con {herr}. Se aborda cómo {obj} paso a paso.",
    "Cómo implementar {tema} usando {herr} y {herr2} para {obj}.",
    "{Tema_cap} con {herr}: buenas prácticas y ejemplos aplicados para {obj}.",
    "Este contenido presenta {tema} y muestra su aplicación con {herr} al {obj}.",
    "Resumen de {tema}. Incluye ejemplos con {herr} orientados a {obj}.",
    "Introducción a {tema} en {herr}, cubriendo los fundamentos necesarios para {obj}.",
    "Aprende {tema} de forma práctica con {herr} y descubre cómo {obj}.",
]

PLANTILLAS_TITULO = [
    "{Tema_cap} con {herr}",
    "Introducción a {tema}",
    "{herr}: {tema}",
    "Guía de {tema}",
    "{Tema_cap} en {herr}",
    "Fundamentos de {tema}",
]


# ---------------------------------------------------------------------------
# Contenidos "de frontera": ejemplos reales que mezclan vocabulario de dos
# categorías. Reciben una etiqueta principal (la más razonable), pero son
# genuinamente ambiguos y sirven para que el modelo NO tenga un desempeño
# artificialmente perfecto. Reflejan cómo es el contenido técnico real.
# ---------------------------------------------------------------------------
EJEMPLOS_FRONTERA = [
    ("Proteger endpoints REST con JWT en Spring Boot",
     "Cómo asegurar una API REST en Spring Boot mediante tokens JWT, filtros de seguridad y control de acceso por roles.", "Backend"),
    ("Conectar una API de Node.js a MongoDB",
     "Integración de un backend en Node.js con MongoDB usando Mongoose para persistir y consultar documentos.", "Backend"),
    ("Servir un modelo de machine learning con FastAPI",
     "Exponer un modelo de scikit-learn ya entrenado a través de una API REST construida con FastAPI.", "Backend"),
    ("Consumir una API REST desde React",
     "Uso de hooks y fetch en React para consumir una API REST y renderizar los datos en componentes.", "Frontend"),
    ("Prevenir ataques XSS en formularios de React",
     "Técnicas para sanitizar entradas y evitar cross-site scripting en formularios controlados de una aplicación React.", "Frontend"),
    ("Desplegar una app Vue con Vite",
     "Configurar el build de producción de una aplicación Vue con Vite y publicarla en un servidor estático.", "Frontend"),
    ("Detección de anomalías en logs de acceso",
     "Análisis de registros de acceso con pandas y scikit-learn para identificar patrones sospechosos de seguridad.", "Ciencia de Datos"),
    ("Pipeline de datos con pandas en contenedores",
     "Ejecución de un pipeline de limpieza y transformación de datos con pandas dentro de contenedores Docker.", "Ciencia de Datos"),
    ("Guardar predicciones de un modelo en PostgreSQL",
     "Persistir las salidas de un modelo de clasificación en una base de datos PostgreSQL para su posterior consulta.", "Ciencia de Datos"),
    ("Desplegar una API FastAPI con Docker y Kubernetes",
     "Empaquetar una API FastAPI en una imagen Docker y orquestar su despliegue con Kubernetes y escalado automático.", "DevOps y Cloud"),
    ("CI/CD para una app React con GitHub Actions",
     "Automatizar pruebas y despliegue de una aplicación React mediante un pipeline de GitHub Actions.", "DevOps y Cloud"),
    ("Escaneo de vulnerabilidades en imágenes Docker",
     "Integrar el escaneo de seguridad de imágenes de contenedores dentro del pipeline de entrega continua.", "DevOps y Cloud"),
    ("Optimizar consultas de una API con índices en PostgreSQL",
     "Mejorar el rendimiento de los endpoints de una API creando índices adecuados y analizando el plan de consulta en PostgreSQL.", "Bases de Datos"),
    ("Cifrado de datos en reposo en Oracle Database",
     "Configurar el cifrado transparente de datos en reposo para proteger la información almacenada en Oracle Database.", "Bases de Datos"),
    ("Modelar datos de eventos para análisis",
     "Diseñar un esquema de base de datos para eventos que facilite después el análisis exploratorio con pandas.", "Bases de Datos"),
    ("Implementar OAuth 2.0 en una API Express",
     "Añadir autenticación y autorización con OAuth 2.0 a una API construida con Express en Node.js.", "Seguridad"),
    ("Buenas prácticas de seguridad para apps Android",
     "Recomendaciones de seguridad para aplicaciones Android: almacenamiento seguro, permisos y comunicación cifrada.", "Seguridad"),
    ("Gestión segura de secretos en Kubernetes",
     "Uso de Vault y secretos de Kubernetes para proteger credenciales dentro de los pipelines de despliegue.", "Seguridad"),
    ("Consumir una API REST desde Android con Retrofit",
     "Integrar una aplicación Android en Kotlin con una API REST usando Retrofit y corrutinas.", "Mobile"),
    ("Almacenamiento local cifrado en apps iOS",
     "Guardar datos sensibles de forma cifrada en el dispositivo en una aplicación iOS desarrollada con Swift.", "Mobile"),
    ("Notificaciones push en Flutter con backend",
     "Implementar notificaciones push en una aplicación Flutter integrada con un servicio backend de mensajería.", "Mobile"),
    ("Autenticación de usuarios en Django REST Framework",
     "Configurar autenticación por token y permisos en una API construida con Django REST Framework.", "Backend"),
]


def _cap(texto: str) -> str:
    return texto[:1].upper() + texto[1:]


def generar_ejemplo(categoria: str, cfg: dict) -> dict:
    tema = random.choice(cfg["temas"])
    herr = random.choice(cfg["herramientas"])
    herr2 = random.choice([h for h in cfg["herramientas"] if h != herr])
    obj = random.choice(cfg["objetivos"])
    tipo = random.choice(TIPOS)

    plantilla_txt = random.choice(PLANTILLAS_TEXTO)
    texto = plantilla_txt.format(
        tipo=tipo, tema=tema, Tema_cap=_cap(tema),
        herr=herr, herr2=herr2, obj=obj,
    )

    plantilla_tit = random.choice(PLANTILLAS_TITULO)
    titulo = plantilla_tit.format(tema=tema, Tema_cap=_cap(tema), herr=herr)

    return {"titulo": titulo, "texto": texto, "categoria": categoria}


def inyectar_ruido(fila: dict) -> dict:
    """Ensucia una fila con problemas realistas de datos del mundo real."""
    f = dict(fila)
    dado = random.random()
    if dado < 0.15:
        f["texto"] = "  " + f["texto"] + "   "          # espacios sobrantes
    elif dado < 0.25:
        f["texto"] = f["texto"] + " <p>Leer más</p>"     # etiqueta HTML
    elif dado < 0.32:
        f["texto"] = f["texto"] + " https://ejemplo.com/ref"  # URL
    elif dado < 0.38:
        f["titulo"] = f["titulo"].upper()               # título en mayúsculas
    return f


def main():
    filas = []
    por_categoria = 32  # ejemplos base por categoría

    for categoria, cfg in CATEGORIAS.items():
        vistos = set()
        intentos = 0
        while len([f for f in filas if f["categoria"] == categoria]) < por_categoria and intentos < 500:
            intentos += 1
            ej = generar_ejemplo(categoria, cfg)
            clave = ej["texto"]
            if clave in vistos:
                continue
            vistos.add(clave)
            filas.append(ej)

    # Contenidos de frontera (mezclan categorías -> ambigüedad realista)
    for titulo, texto, categoria in EJEMPLOS_FRONTERA:
        filas.append({"titulo": titulo, "texto": texto, "categoria": categoria})

    # Duplicados intencionales (para probar la deduplicación en el EDA)
    duplicados = random.sample(filas, 14)
    filas.extend([dict(d) for d in duplicados])

    # Ruido en ~35% de las filas
    filas = [inyectar_ruido(f) if random.random() < 0.35 else f for f in filas]

    # Un par de filas casi vacías (para probar filtrado por longitud mínima)
    filas.append({"titulo": "Nota", "texto": "ok", "categoria": "Backend"})
    filas.append({"titulo": "Pendiente", "texto": "   ", "categoria": "Frontend"})

    random.shuffle(filas)
    for i, f in enumerate(filas, start=1):
        f["id"] = i

    salida = Path(__file__).parent / "contenidos.csv"
    with open(salida, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "titulo", "texto", "categoria"])
        writer.writeheader()
        for f in filas:
            writer.writerow({k: f[k] for k in ["id", "titulo", "texto", "categoria"]})

    print(f"Dataset generado: {salida}")
    print(f"Total de filas (con ruido y duplicados): {len(filas)}")
    conteo = {}
    for f in filas:
        conteo[f["categoria"]] = conteo.get(f["categoria"], 0) + 1
    print("Distribución por categoría:")
    for cat, n in sorted(conteo.items()):
        print(f"  {cat}: {n}")


if __name__ == "__main__":
    main()
