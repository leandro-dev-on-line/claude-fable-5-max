"""
Entrenamiento del modelo de clasificación temática de TechMind.

Reproduce en un script lo mismo que el notebook, pero pensado para ejecutarse de
forma automatizada (por ejemplo, para regenerar los artefactos antes de desplegar
la API). Pasos:

  1. Carga del dataset (data/contenidos.csv)
  2. Limpieza: quitar duplicados y textos demasiado cortos, normalizar texto
  3. Vectorización TF-IDF (1-gramas y 2-gramas, stopwords en español)
  4. Clasificador: Regresión Logística
  5. Evaluación: accuracy, precision/recall/F1 (macro) y validación cruzada
  6. Serialización de artefactos en modelo/  (joblib + metadata.json)

Uso:
    python entrenar.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

# Permite importar el paquete api aunque se ejecute desde otra ruta.
RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from api.procesamiento_texto import STOPWORDS_ES, limpiar_texto, unir_titulo_texto  # noqa: E402

SEMILLA = 42
LONGITUD_MINIMA = 15  # nº mínimo de caracteres del texto limpio para conservar la fila
DIR_DATOS = RAIZ / "data" / "contenidos.csv"
DIR_MODELO = RAIZ / "modelo"


def cargar_y_limpiar(ruta: Path) -> pd.DataFrame:
    """Carga el CSV y aplica limpieza básica de datos."""
    df = pd.read_csv(ruta)
    n_inicial = len(df)

    # Documento de trabajo = título + texto, ya normalizado
    df["texto_limpio"] = [
        unir_titulo_texto(t, x) for t, x in zip(df["titulo"], df["texto"])
    ]

    # Filtrar textos demasiado cortos (ruido / filas vacías)
    df = df[df["texto_limpio"].str.len() >= LONGITUD_MINIMA].copy()
    n_tras_longitud = len(df)

    # Eliminar duplicados sobre el texto ya normalizado
    df = df.drop_duplicates(subset=["texto_limpio"]).reset_index(drop=True)
    n_final = len(df)

    print("Limpieza de datos:")
    print(f"  Filas iniciales:              {n_inicial}")
    print(f"  Tras filtrar textos cortos:   {n_tras_longitud} (-{n_inicial - n_tras_longitud})")
    print(f"  Tras eliminar duplicados:     {n_final} (-{n_tras_longitud - n_final})")
    print()
    print("Distribución de clases (post-limpieza):")
    print(df["categoria"].value_counts().to_string())
    print()
    return df


def construir_pipeline() -> Pipeline:
    """Pipeline TF-IDF + Regresión Logística."""
    vectorizador = TfidfVectorizer(
        stop_words=sorted(STOPWORDS_ES),
        ngram_range=(1, 2),      # unigramas y bigramas ("spring boot", "api rest")
        min_df=1,                # conserva términos poco frecuentes pero discriminantes (p. ej. "java")
        sublinear_tf=True,       # escala logarítmica de la frecuencia de término
    )
    clasificador = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",  # compensa pequeños desbalances entre categorías
        random_state=SEMILLA,
    )
    return Pipeline([("tfidf", vectorizador), ("clf", clasificador)])


def evaluar(pipeline: Pipeline, X_train, X_test, y_train, y_test) -> dict:
    """Entrena, evalúa y devuelve un diccionario de métricas."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print("=" * 55)
    print("EVALUACIÓN EN EL CONJUNTO DE PRUEBA")
    print("=" * 55)
    print(f"Accuracy:            {acc:.4f}")
    print(f"Precision (macro):   {prec:.4f}")
    print(f"Recall (macro):      {rec:.4f}")
    print(f"F1-score (macro):    {f1:.4f}")
    print()
    print("Reporte de clasificación por categoría:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Validación cruzada sobre todo el conjunto (estimación más honesta)
    X_full = pd.concat([X_train, X_test])
    y_full = pd.concat([y_train, y_test])
    cv = cross_val_score(construir_pipeline(), X_full, y_full, cv=5, scoring="f1_macro")
    print(f"F1-macro validación cruzada (5 folds): "
          f"{cv.mean():.4f} +/- {cv.std():.4f}")
    print()

    etiquetas = sorted(y_test.unique())
    matriz = confusion_matrix(y_test, y_pred, labels=etiquetas)

    return {
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1), 4),
        "f1_macro_cv_media": round(float(cv.mean()), 4),
        "f1_macro_cv_std": round(float(cv.std()), 4),
        "matriz_confusion": matriz.tolist(),
        "etiquetas_matriz": etiquetas,
    }


def main():
    DIR_MODELO.mkdir(exist_ok=True)
    df = cargar_y_limpiar(DIR_DATOS)

    X = df["texto_limpio"]
    y = df["categoria"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEMILLA, stratify=y
    )

    pipeline = construir_pipeline()
    metricas = evaluar(pipeline, X_train, X_test, y_train, y_test)

    # Re-entrenar con TODOS los datos para el modelo final que sirve la API
    pipeline_final = construir_pipeline()
    pipeline_final.fit(X, y)

    # --- Serialización de artefactos ---
    ruta_modelo = DIR_MODELO / "modelo_techmind.joblib"
    joblib.dump(pipeline_final, ruta_modelo)

    # Corpus para el motor de recomendaciones (similitud del coseno)
    corpus = {
        "ids": df["id"].tolist(),
        "titulos": df["titulo"].tolist(),
        "categorias": df["categoria"].tolist(),
        "docs_limpios": df["texto_limpio"].tolist(),
        "resumenes": [str(x)[:160] for x in df["texto"].tolist()],
    }
    joblib.dump(corpus, DIR_MODELO / "corpus.joblib")

    metadata = {
        "nombre_modelo": "TechMind - Clasificador temático de contenido técnico",
        "version": "1.0.0",
        "algoritmo": "TF-IDF (1-2 gramas) + Regresión Logística",
        "categorias": sorted(y.unique().tolist()),
        "n_documentos_entrenamiento": int(len(df)),
        "metricas": metricas,
        "parametros": {
            "tfidf_ngram_range": [1, 2],
            "tfidf_min_df": 1,
            "tfidf_sublinear_tf": True,
            "logreg_class_weight": "balanced",
            "longitud_minima_texto": LONGITUD_MINIMA,
        },
        "versiones_librerias": {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "fecha_entrenamiento": datetime.now(timezone.utc).isoformat(),
    }
    with open(DIR_MODELO / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)

    print("Artefactos guardados en:", DIR_MODELO)
    for p in sorted(DIR_MODELO.glob("*")):
        print(f"  {p.name}  ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
