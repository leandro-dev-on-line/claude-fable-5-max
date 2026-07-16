"""
Ensambla dashboard/techmind_web.html: página autónoma (sin servidor) que
incrusta el motor JS (web/motor.js) y el modelo exportado (web/modelo_web.json),
reutilizando el diseño y los estilos del dashboard (dashboard/index.html).

Uso (desde la raíz del proyecto), después de exportar el modelo:
    python web/exportar_modelo.py
    python web/construir_web.py
"""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
motor_js = (RAIZ / "web" / "motor.js").read_text(encoding="utf-8")
modelo_json = (RAIZ / "web" / "modelo_web.json").read_text(encoding="utf-8")
html = (RAIZ / "dashboard" / "index.html").read_text(encoding="utf-8")
metricas = json.loads(modelo_json)["metricas"]

antes = html.split("<script>")[0]
antes = antes.replace(
    "sugiere contenidos relacionados de la base de conocimiento.",
    "sugiere contenidos relacionados de la base de conocimiento. "
    "Todo se ejecuta en tu navegador, sin servidor.",
)
antes = antes.replace("comprobando API…", "cargando modelo…")
antes = antes.replace(
    'Documentación interactiva en <code>/docs</code> · API en <code>/contenido</code> · TF-IDF + Regresión Logística',
    f'Se ejecuta 100% en el navegador · mismo modelo que la API '
    f'(TF-IDF + Regresión Logística) · F1-macro CV {metricas["f1_macro_cv_media"]:.3f}',
)

extra_css = """
  .jsonbox{margin-top:22px; border-top:1px solid var(--line); padding-top:14px}
  .jsonbox summary{font-family:var(--mono); font-size:12px; color:var(--primary); cursor:pointer; letter-spacing:.03em}
  .jsonbox pre{background:#0f1420; color:#d7e2ee; border-radius:8px; padding:14px; overflow:auto; font-family:var(--mono); font-size:12px; line-height:1.5; margin-top:10px; max-height:340px}
</style>"""
antes = antes.replace("</style>", extra_css, 1)

wiring = r"""
const motor = TechMind.crearMotor(MODELO);
(function(){
  const dot = document.getElementById("dot");
  const txt = document.getElementById("statusText");
  dot.className = "dot on";
  txt.textContent = "modelo cargado en el navegador";
})();

function escapar(s){ const d=document.createElement("div"); d.textContent=s??""; return d.innerHTML; }

function pintarResultado(d){
  const cont = document.getElementById("resultado");
  const pct = Math.round(d.probabilidad*100);
  const probs = Object.entries(d.probabilidades||{});
  const maxProb = probs.length ? probs[0][1] : 1;
  const barras = probs.map(([cat,p],i)=>{
    const w = Math.round((p/maxProb)*100);
    return `<div class="bar ${i===0?'lead':''}"><span class="name">${escapar(cat)}</span>`
      + `<span class="track"><span style="width:${w}%"></span></span>`
      + `<span class="pct">${(p*100).toFixed(1)}%</span></div>`;
  }).join("");
  const claves = (d.informacion_adicional||[]).map(k=>`<span class="tag">${escapar(k)}</span>`).join("")
    || `<span class="empty">Sin palabras clave.</span>`;
  const recos = (d.recomendaciones||[]).map(r=>`
    <div class="rec"><div class="rtop"><span class="rtitle">${escapar(r.titulo)}</span>`
    + `<span class="rsim">${(r.similitud*100).toFixed(0)}% similar</span></div>`
    + `<div class="rcat">${escapar(r.categoria)}</div><div class="rsum">${escapar(r.resumen)}</div></div>`).join("")
    || `<span class="empty">Sin contenidos relacionados.</span>`;
  cont.innerHTML = `
    <div class="verdict"><span class="cat">${escapar(d.categoria)}</span>
      <span><span class="conf-num">${pct}%</span><br><span class="conf-label">confianza</span></span></div>
    <div class="meter"><span style="width:${pct}%"></span></div>
    <div class="section-t">Palabras clave</div><div class="tags">${claves}</div>
    <div class="section-t">Distribución por categoría</div><div class="bars">${barras}</div>
    <div class="section-t">Contenidos relacionados</div>${recos}
    <details class="jsonbox"><summary>Ver respuesta JSON</summary>
      <pre>${escapar(JSON.stringify(d, null, 2))}</pre></details>`;
}

function analizar(){
  const titulo = document.getElementById("titulo").value.trim();
  const texto  = document.getElementById("texto").value.trim();
  const cont   = document.getElementById("resultado");
  if(!texto){ cont.innerHTML = `<div class="err">Escribe algún texto para analizar.</div>`; return; }
  try{ pintarResultado(motor.procesar(titulo, texto)); }
  catch(e){ cont.innerHTML = `<div class="err">Ocurrió un error: ${escapar(String(e))}</div>`; }
}

document.getElementById("analizar").addEventListener("click", analizar);
document.getElementById("limpiar").addEventListener("click", ()=>{
  document.getElementById("titulo").value="";
  document.getElementById("texto").value="";
  document.getElementById("resultado").innerHTML =
    `<div class="empty">Aún no hay resultados.<span class="mono">procesar(titulo, texto) → { categoria, probabilidad, informacion_adicional, recomendaciones }</span></div>`;
});
document.querySelectorAll(".chip-ex").forEach(c=>c.addEventListener("click", ()=>{
  document.getElementById("titulo").value = c.dataset.t;
  document.getElementById("texto").value  = c.dataset.x;
  analizar();
}));
document.getElementById("texto").addEventListener("keydown",(e)=>{
  if((e.metaKey||e.ctrlKey)&&e.key==="Enter") analizar();
});
"""

final = (
    antes
    + "<script>\n" + motor_js + "\n</script>\n"
    + "<script>\nconst MODELO = " + modelo_json + ";\n</script>\n"
    + "<script>\n" + wiring + "\n</script>\n"
    + "</body>\n</html>\n"
)
salida = RAIZ / "dashboard" / "techmind_web.html"
salida.write_text(final, encoding="utf-8")
print(f"Escrito {salida} ({salida.stat().st_size/1024:.0f} KB)")
