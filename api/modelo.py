"""
Servicio de inferencia de TechMind.

Carga los artefactos del modelo (desde OCI Object Storage si está configurado, o
del disco local en su defecto) y expone tres capacidades sobre un contenido:

  1. Clasificación temática          -> categoría + probabilidades
  2. Extracción de palabras clave    -> términos TF-IDF más relevantes
  3. Recomendación de contenidos     -> similitud del coseno contra el corpus

Todo se combina en `procesar()`, que devuelve la respuesta completa de la API.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np

from .config import config
from .procesamiento_texto import unir_titulo_texto


class ServicioTechMind:
    """Encapsula el modelo y la lógica de inferencia (patrón singleton)."""

    def __init__(self) -> None:
        self.pipeline = None
        self.tfidf = None
        self.clf = None
        self.corpus = None
        self.metadata: dict = {}
        self.nombres_features = None
        self.matriz_corpus = None
        self.fuente_artefactos = "no cargado"

    # ------------------------------------------------------------------ carga
    def cargar(self) -> None:
        """Carga artefactos y prepara las estructuras de inferencia."""
        dir_modelo = config.dir_modelo
        self.fuente_artefactos = "local"

        # Si OCI está activo, intenta descargar los artefactos al directorio local.
        if config.usar_oci:
            try:
                from . import oci_storage
                if oci_storage.disponible():
                    oci_storage.descargar_artefactos(dir_modelo)
                    self.fuente_artefactos = "OCI Object Storage"
            except Exception as exc:  # noqa: BLE001
                # No abortamos: caemos a los artefactos locales si existen.
                print(f"[OCI] No se pudieron descargar artefactos ({exc}). "
                      f"Se usarán los locales si están disponibles.")

        ruta_modelo = dir_modelo / config.nombre_modelo
        ruta_corpus = dir_modelo / config.nombre_corpus
        ruta_meta = dir_modelo / config.nombre_metadata

        if not ruta_modelo.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {ruta_modelo}. "
                f"Ejecuta 'python entrenar.py' o configura OCI."
            )

        self.pipeline = joblib.load(ruta_modelo)
        self.tfidf = self.pipeline.named_steps["tfidf"]
        self.clf = self.pipeline.named_steps["clf"]
        self.nombres_features = self.tfidf.get_feature_names_out()

        if ruta_corpus.exists():
            self.corpus = joblib.load(ruta_corpus)
            # Matriz TF-IDF del corpus (vectores L2-normalizados -> el producto
            # punto equivale a la similitud del coseno).
            self.matriz_corpus = self.tfidf.transform(self.corpus["docs_limpios"])

        if ruta_meta.exists():
            with open(ruta_meta, encoding="utf-8") as fh:
                self.metadata = json.load(fh)

    @property
    def cargado(self) -> bool:
        return self.pipeline is not None

    # ---------------------------------------------------------- clasificación
    def clasificar(self, doc_limpio: str) -> tuple[str, float, dict[str, float]]:
        proba = self.pipeline.predict_proba([doc_limpio])[0]
        clases = list(self.clf.classes_)
        idx = int(np.argmax(proba))
        categoria = clases[idx]
        probabilidad = round(float(proba[idx]), 4)
        probabilidades = {c: round(float(p), 4) for c, p in zip(clases, proba)}
        # Ordenadas de mayor a menor para lectura cómoda
        probabilidades = dict(
            sorted(probabilidades.items(), key=lambda kv: kv[1], reverse=True)
        )
        return categoria, probabilidad, probabilidades

    # -------------------------------------------------------- palabras clave
    # Palabras que no aportan como término clave dentro de un bigrama
    _CONECTORES = {
        "utilizando", "usando", "para", "con", "los", "las", "una", "del",
        "creacion", "aplicacion", "forma", "través", "traves", "fin", "paso",
    }

    def extraer_palabras_clave(self, doc_limpio: str, texto_original: str,
                               top_n: int = 5) -> list[str]:
        """Devuelve los términos con mayor peso TF-IDF en el documento.

        Aplica dos mejoras de calidad:
          - Deduplica n-gramas solapados: si se elige "spring boot", descarta los
            unigramas "spring" y "boot" que quedan contenidos en él.
          - Descarta bigramas que solo contienen conectores poco informativos.

        Recupera además el formato original (mayúsculas) buscando el término en el
        texto original, de modo que salga "API REST" en lugar de "api rest".
        """
        vector = self.tfidf.transform([doc_limpio]).toarray()[0]
        indices = np.nonzero(vector)[0]
        if len(indices) == 0:
            return []
        ordenados = sorted(indices, key=lambda i: vector[i], reverse=True)
        candidatos = [self.nombres_features[i] for i in ordenados]

        seleccion: list[tuple[frozenset, str]] = []  # (tokens, forma_display)
        for termino in candidatos:
            tokens = frozenset(termino.split())
            # bigrama compuesto solo por conectores -> se descarta
            if len(tokens) > 1 and tokens <= self._CONECTORES:
                continue
            # recupera la forma original; descarta bigramas "artificiales"
            display = self._display_o_none(termino, texto_original)
            if display is None:
                continue
            # ya representado por una frase igual o más larga ya seleccionada
            if any(tokens <= sel for sel, _ in seleccion):
                continue
            # esta frase contiene a otras ya seleccionadas -> las reemplaza todas
            seleccion = [(s, d) for s, d in seleccion if not (s < tokens)]
            seleccion.append((tokens, display))
            if len(seleccion) >= top_n:
                break

        return [d for _, d in seleccion[:top_n]]

    @staticmethod
    def _display_o_none(termino: str, texto_original: str) -> str | None:
        """Recupera la forma original (con mayúsculas) del término.

        Para términos de una sola palabra, devuelve la coincidencia o la palabra
        capitalizada. Para bigramas, exige que las palabras aparezcan CONTIGUAS en
        el texto original (solo separadas por espacios, guion o barra); si no,
        devuelve None para descartar bigramas que quedaron pegados de forma
        artificial al eliminar stopwords (p. ej. "postgresql mejorar").
        """
        tokens = termino.split()
        if len(tokens) == 1:
            m = re.search(r"\b" + re.escape(tokens[0]) + r"\b",
                          texto_original, flags=re.IGNORECASE | re.UNICODE)
            return m.group(0) if m else tokens[0].capitalize()

        patron = r"\b" + r"[\s\-/]+".join(re.escape(t) for t in tokens) + r"\b"
        m = re.search(patron, texto_original, flags=re.IGNORECASE | re.UNICODE)
        return m.group(0) if m else None

    # ------------------------------------------------------- recomendaciones
    def recomendar(self, doc_limpio: str, top_n: int = 3) -> list[dict]:
        if self.matriz_corpus is None or self.corpus is None:
            return []
        vector = self.tfidf.transform([doc_limpio])
        similitudes = (self.matriz_corpus @ vector.T).toarray().ravel()
        orden = np.argsort(similitudes)[::-1]

        recomendaciones = []
        for i in orden:
            sim = float(similitudes[i])
            if sim <= 0.0:
                break
            if sim >= 0.9999:  # prácticamente idéntico al de entrada: se omite
                continue
            recomendaciones.append({
                "titulo": self.corpus["titulos"][i],
                "categoria": self.corpus["categorias"][i],
                "resumen": self.corpus["resumenes"][i],
                "similitud": round(sim, 4),
            })
            if len(recomendaciones) >= top_n:
                break
        return recomendaciones

    # ------------------------------------------------------------- combinado
    def procesar(self, titulo: str, texto: str) -> dict:
        doc_limpio = unir_titulo_texto(titulo, texto)
        texto_original = f"{titulo or ''}. {texto or ''}"

        categoria, probabilidad, probabilidades = self.clasificar(doc_limpio)
        palabras = self.extraer_palabras_clave(
            doc_limpio, texto_original, config.top_palabras_clave
        )
        recomendaciones = self.recomendar(doc_limpio, config.top_recomendaciones)

        return {
            "titulo": titulo or "",
            "categoria": categoria,
            "probabilidad": probabilidad,
            "informacion_adicional": palabras,
            "probabilidades": probabilidades,
            "recomendaciones": recomendaciones,
        }


# Instancia única compartida por la aplicación
servicio = ServicioTechMind()
