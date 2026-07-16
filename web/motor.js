// Motor de inferencia de TechMind en JavaScript puro.
// Reproduce el pipeline TF-IDF (sublineal + L2) + Regresión Logística (softmax),
// más extracción de palabras clave y recomendación por similitud del coseno.
// Funciona en el navegador y en Node.

(function (global) {
  const CLASE_LETRAS = "a-záéíóúüñ0-9";
  const RE_HTML = /<[^>]+>/g;
  const RE_URL = /https?:\/\/\S+|www\.\S+/g;
  const RE_NOALNUM = /[^a-záéíóúüñ0-9\s]/g;
  const RE_ESPACIOS = /\s+/g;
  const RE_TOKEN = /[a-záéíóúüñ0-9]{2,}/g;

  function limpiar(texto) {
    if (texto == null) return "";
    let t = String(texto).toLowerCase();
    t = t.replace(RE_HTML, " ").replace(RE_URL, " ")
         .replace(RE_NOALNUM, " ").replace(RE_ESPACIOS, " ").trim();
    return t;
  }
  function unir(titulo, texto) {
    return limpiar(`${titulo || ""} ${texto || ""}`);
  }
  function esc(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

  function crearMotor(M) {
    const idxDe = new Map();
    M.vocabulario.forEach((t, i) => idxDe.set(t, i));
    const STOP = new Set(M.stopwords);
    const CONECT = new Set(M.conectores);

    function ngramas(docLimpio) {
      const toks = (docLimpio.match(RE_TOKEN) || []).filter(t => !STOP.has(t));
      const grams = toks.slice();
      for (let i = 0; i < toks.length - 1; i++) grams.push(toks[i] + " " + toks[i + 1]);
      return grams;
    }

    // Vector TF-IDF disperso y normalizado (L2): Map indice -> valor
    function transform(docLimpio) {
      const counts = new Map();
      for (const g of ngramas(docLimpio)) {
        const j = idxDe.get(g);
        if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
      }
      const vec = new Map();
      let sq = 0;
      for (const [j, c] of counts) {
        const v = (1 + Math.log(c)) * M.idf[j];   // sublinear_tf * idf
        vec.set(j, v); sq += v * v;
      }
      const norm = Math.sqrt(sq);
      if (norm > 0) for (const [j, v] of vec) vec.set(j, v / norm);
      return vec;
    }

    function clasificar(vec) {
      const scores = M.coef.map((fila, c) => {
        let s = M.intercepto[c];
        for (const [j, v] of vec) s += v * fila[j];
        return s;
      });
      const max = Math.max(...scores);
      const exps = scores.map(s => Math.exp(s - max));
      const suma = exps.reduce((a, b) => a + b, 0);
      const probs = {};
      M.clases.forEach((cl, c) => { probs[cl] = exps[c] / suma; });
      const ordenadas = Object.entries(probs).sort((a, b) => b[1] - a[1]);
      return {
        categoria: ordenadas[0][0],
        probabilidad: ordenadas[0][1],
        probabilidades: Object.fromEntries(ordenadas),
      };
    }

    function displayONull(termino, original) {
      const toks = termino.split(" ");
      const core = toks.length === 1
        ? esc(toks[0])
        : toks.map(esc).join("[\\s\\-/]+");
      const re = new RegExp(`(?:^|[^${CLASE_LETRAS}])(${core})(?=[^${CLASE_LETRAS}]|$)`, "iu");
      const m = re.exec(original);
      if (m) return m[1];
      if (toks.length === 1) return toks[0][0].toUpperCase() + toks[0].slice(1);
      return null; // bigrama no contiguo -> se descarta
    }

    function palabrasClave(vec, original, topN) {
      topN = topN || M.top_palabras_clave;
      const cand = [...vec.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0])
        .map(([j]) => M.vocabulario[j]);
      const sel = []; // {tokens:Set, display}
      for (const termino of cand) {
        const arr = termino.split(" ");
        const tokens = new Set(arr);
        if (arr.length > 1 && arr.every(t => CONECT.has(t))) continue;
        const display = displayONull(termino, original);
        if (display === null) continue;
        const esSub = sel.some(s => [...tokens].every(t => s.tokens.has(t)));
        if (esSub) continue;
        // quita seleccionadas que sean subconjunto estricto de la actual
        for (let i = sel.length - 1; i >= 0; i--) {
          const s = sel[i];
          const subset = [...s.tokens].every(t => tokens.has(t));
          if (subset && s.tokens.size < tokens.size) sel.splice(i, 1);
        }
        sel.push({ tokens, display });
        if (sel.length >= topN) break;
      }
      return sel.slice(0, topN).map(s => s.display);
    }

    // Precomputa los vectores del corpus para las recomendaciones
    const corpusVecs = M.corpus.docs_limpios.map(d => transform(d));

    function recomendar(vec, topN) {
      topN = topN || M.top_recomendaciones;
      const sims = corpusVecs.map((cv, i) => {
        let dot = 0;
        // itera sobre el vector más pequeño
        const [a, b] = vec.size < cv.size ? [vec, cv] : [cv, vec];
        for (const [j, v] of a) { const w = b.get(j); if (w !== undefined) dot += v * w; }
        return { i, sim: dot };
      }).sort((x, y) => y.sim - x.sim);

      const out = [];
      for (const { i, sim } of sims) {
        if (sim <= 0) break;
        if (sim >= 0.9999) continue; // idéntico al de entrada
        out.push({
          titulo: M.corpus.titulos[i],
          categoria: M.corpus.categorias[i],
          resumen: M.corpus.resumenes[i],
          similitud: Math.round(sim * 10000) / 10000,
        });
        if (out.length >= topN) break;
      }
      return out;
    }

    function procesar(titulo, texto) {
      const original = `${titulo || ""} ${texto || ""}`.trim();
      const doc = unir(titulo, texto);
      const vec = transform(doc);
      const c = clasificar(vec);
      return {
        titulo: titulo || null,
        categoria: c.categoria,
        probabilidad: Math.round(c.probabilidad * 10000) / 10000,
        informacion_adicional: palabrasClave(vec, original),
        probabilidades: Object.fromEntries(
          Object.entries(c.probabilidades).map(([k, v]) => [k, Math.round(v * 10000) / 10000])
        ),
        recomendaciones: recomendar(vec),
      };
    }

    return { procesar, clasificar, transform, palabrasClave, recomendar, unir, limpiar };
  }

  global.TechMind = { crearMotor, limpiar, unir };
  if (typeof module !== "undefined" && module.exports) module.exports = global.TechMind;
})(typeof globalThis !== "undefined" ? globalThis : this);
