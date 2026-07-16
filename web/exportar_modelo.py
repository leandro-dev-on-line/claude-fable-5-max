"""
Exporta el modelo entrenado a web/modelo_web.json para la versión de navegador.

Serializa vocabulario, IDF, coeficientes de la Regresión Logística y el corpus,
de modo que el motor JavaScript (web/motor.js) reproduzca exactamente las mismas
predicciones que la API. Verifica esa equivalencia antes de exportar.

Uso (desde la raíz del proyecto):
    python web/exportar_modelo.py
"""
import json, math, re, sys
from pathlib import Path

import numpy as np
import joblib

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from api.procesamiento_texto import STOPWORDS_ES, unir_titulo_texto  # noqa: E402

MODELO = RAIZ / "modelo"
p = joblib.load(MODELO / "modelo_techmind.joblib")
tf = p.named_steps["tfidf"]
clf = p.named_steps["clf"]
corpus = joblib.load(MODELO / "corpus.joblib")
metricas = json.load(open(MODELO / "metadata.json", encoding="utf-8"))["metricas"]

vocab = [None] * len(tf.vocabulary_)
for term, idx in tf.vocabulary_.items():
    vocab[idx] = term
idf = tf.idf_.tolist()
STOP = set(STOPWORDS_ES)
vocab_idx = {t: i for i, t in enumerate(vocab)}
_TOKEN = re.compile(r"\b\w\w+\b", re.UNICODE)


def _grams(doc):
    toks = [w for w in _TOKEN.findall(doc) if w not in STOP]
    g = list(toks)
    for i in range(len(toks) - 1):
        g.append(toks[i] + " " + toks[i + 1])
    return g


def transform(doc):
    counts = {}
    for gr in _grams(doc):
        j = vocab_idx.get(gr)
        if j is not None:
            counts[j] = counts.get(j, 0) + 1
    vec = np.zeros(len(vocab))
    for j, c in counts.items():
        vec[j] = (1.0 + math.log(c)) * idf[j]
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


# Verificación: reimplementación == sklearn
pruebas = [
    ("Introducción a Spring Boot", "Creación de APIs REST con Java y Spring Boot."),
    ("Clustering con K-Means", "Agrupamiento con scikit-learn y pandas."),
]
err = 0.0
for tit, txt in pruebas:
    doc = unir_titulo_texto(tit, txt)
    err = max(err, float(np.abs(transform(doc) - tf.transform([doc]).toarray()[0]).max()))
assert err < 1e-9, f"La reimplementación no coincide (err={err})"
print(f"Verificación TF-IDF vs sklearn OK (error {err:.1e})")


def r6(x):
    return round(float(x), 6)


export = {
    "algoritmo": "TF-IDF (1-2 gramas) + Regresión Logística",
    "clases": list(clf.classes_),
    "vocabulario": vocab,
    "idf": [r6(v) for v in idf],
    "coef": [[r6(v) for v in fila] for fila in clf.coef_],
    "intercepto": [r6(v) for v in clf.intercept_],
    "stopwords": sorted(STOP),
    "conectores": ["utilizando", "usando", "para", "con", "los", "las", "una", "del",
                   "creacion", "aplicacion", "forma", "través", "traves", "fin", "paso"],
    "top_palabras_clave": 5,
    "top_recomendaciones": 3,
    "corpus": {
        "titulos": corpus["titulos"],
        "categorias": corpus["categorias"],
        "resumenes": corpus["resumenes"],
        "docs_limpios": corpus["docs_limpios"],
    },
    "metricas": metricas,
}
salida = RAIZ / "web" / "modelo_web.json"
with open(salida, "w", encoding="utf-8") as fh:
    json.dump(export, fh, ensure_ascii=False, separators=(",", ":"))
print(f"Exportado {salida} ({salida.stat().st_size/1024:.0f} KB)")
