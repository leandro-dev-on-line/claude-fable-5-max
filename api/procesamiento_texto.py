"""
Procesamiento de texto en español para TechMind.

Este módulo es la ÚNICA fuente de verdad para la limpieza de texto. Tanto el
entrenamiento del modelo como la API en producción importan `limpiar_texto`
desde aquí, de modo que el texto que ve el modelo al predecir se procesa
exactamente igual que el texto con el que fue entrenado.

Decisión de diseño: la limpieza se aplica en código (no se serializa dentro del
modelo). Así el artefacto .joblib no depende de importar funciones personalizadas
al des-serializar, lo que hace el despliegue más robusto.
"""

import re
import unicodedata

# Stopwords en español (lista propia; scikit-learn solo trae inglés).
STOPWORDS_ES = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "aquel", "aquella",
    "aquellas", "aquellos", "aqui", "aquí", "como", "con", "contra", "cual",
    "cuales", "cuando", "de", "del", "desde", "donde", "dos", "el", "él", "ella",
    "ellas", "ellos", "en", "entre", "era", "eran", "es", "esa", "esas", "ese",
    "eso", "esos", "esta", "estas", "este", "esto", "estos", "estar", "esté",
    "fin", "fue", "fueron", "ha", "hace", "hacer", "hacia", "han", "hasta", "hay",
    "la", "las", "le", "les", "lo", "los", "mas", "más", "me", "mi", "mis",
    "mucho", "muchos", "muy", "nada", "ni", "no", "nos", "nosotros", "o", "otra",
    "otras", "otro", "otros", "para", "pero", "poco", "por", "porque", "que",
    "qué", "quien", "quienes", "se", "sea", "según", "ser", "si", "sí", "sin",
    "sobre", "solo", "sólo", "son", "su", "sus", "tal", "también", "tan", "tanto",
    "te", "tiene", "tienen", "todo", "todos", "tu", "tus", "un", "una", "unas",
    "uno", "unos", "usa", "usar", "uso", "vez", "ya", "yo", "e", "u", "les",
    "cómo", "cual", "cuál", "manera", "forma", "paso", "pasos", "fines", "aplica",
    "aplicada", "aplicadas", "aplicado", "aplicados", "cubre", "cubriendo",
    "incluye", "presenta", "muestra", "aprende", "descubre", "orientado",
    "orientados", "buenas", "practicas", "prácticas", "ejemplos", "ejemplo",
    "contenido", "este", "esta", "fundamentos", "introduccion", "introducción",
    "resumen", "guia", "guía", "tutorial", "articulo", "artículo", "curso",
    "video", "documentacion", "documentación", "material", "referencia", "nota",
    "anotacion", "anotación", "estudio", "conceptos", "concepto",
    "utilizando", "usando", "creacion", "creación", "creando", "presentan",
    "presentar", "explican", "explica", "aborda", "básicos", "básico", "básicas",
    "necesarios", "necesario", "objetivo",
}

# Patrones de limpieza precompilados
_RE_HTML = re.compile(r"<[^>]+>")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_NO_ALFANUM = re.compile(r"[^a-záéíóúüñ0-9\s]")
_RE_ESPACIOS = re.compile(r"\s+")


def limpiar_texto(texto: str) -> str:
    """Normaliza un texto técnico en español.

    Pasos: minúsculas -> quitar HTML -> quitar URLs -> quitar signos ->
    normalizar espacios. Conserva acentos y la ñ (son significativos en
    español), pero elimina otros signos de puntuación.
    """
    if texto is None:
        return ""
    t = str(texto).lower()
    t = _RE_HTML.sub(" ", t)
    t = _RE_URL.sub(" ", t)
    t = _RE_NO_ALFANUM.sub(" ", t)
    t = _RE_ESPACIOS.sub(" ", t).strip()
    return t


def unir_titulo_texto(titulo: str, texto: str) -> str:
    """Combina título y texto en un solo documento antes de limpiar.

    El título suele contener las palabras más discriminantes (la tecnología o
    el tema principal), por eso lo incluimos en la señal de entrada del modelo.
    """
    return limpiar_texto(f"{titulo or ''} {texto or ''}")


def quitar_acentos(texto: str) -> str:
    """Utilidad auxiliar para comparaciones insensibles a acentos."""
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))
