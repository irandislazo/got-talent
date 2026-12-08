# ═══════════════════════════════════════════════════════════════
# CELDA EXTRA: 🎬 VISOR DE VIDEOS TERMINADOS (sin GPU, 100% autónoma)
#
# - Muestra SOLO los videos finales de la carpeta de un video (proyecto):
#     · Etapa 2 final   (etapa2_dialogos/etapa2_final.mp4)
#     · Etapa 3 final   (etapa3_cancion/cancion_final.mp4)
#     · Etapa 4 final   (etapa4_dialogos/etapa4_final.mp4)
#     · VIDEO FINAL     (VIDEO_FINAL.mp4, el que une todas las etapas)
#   No muestra fragmentos sueltos, clips de 5 s, previews ni temporales.
# - Por defecto abre el video que se está trabajando (el de ui_state.json);
#   si no hay, el más reciente. Puedes elegir cualquier otro del desplegable.
# - Cada video se reproduce y descarga desde la propia interfaz del notebook.
# - NO usa GPU, NO usa torch, NO depende de ninguna otra celda: solo lee
#   archivos en disco (y ffprobe, opcional, para la duración).
# - UI 100% nativa del notebook (ipywidgets): sin servidores ni enlaces.
# ═══════════════════════════════════════════════════════════════
import os, json, glob, time, subprocess

try:
    from gottalent.ui_kit import *
except ImportError:
    from ui_kit import *   # notebook: ui_kit.py en la misma carpeta

# ── Rutas (se detectan solas; cambia _VV_ROOT_FORZADO si usas otra) ──
_VV_ROOT_FORZADO = ""   # ej: "/kaggle/working/VideoAutomationProject"
_VV_ROOT_CANDIDATOS = [r for r in [
    _VV_ROOT_FORZADO,
    "/kaggle/working/VideoAutomationProject",
] if r]

def _vv_root():
    for r in _VV_ROOT_CANDIDATOS:
        if os.path.isdir(os.path.join(r, "videos")):
            return r
    return _VV_ROOT_CANDIDATOS[-1]

_VV_ROOT   = _vv_root()
_VV_VIDEOS = os.path.join(_VV_ROOT, "videos")
_VV_STATE  = os.path.join(_VV_ROOT, "ui_state.json")

# Etapa → (clave en estado.json, rutas por defecto relativas a la carpeta del video)
_VV_ETAPAS = [
    ("etapa2", "🎙️ Etapa 2 — Diálogos iniciales", ["etapa2_dialogos/etapa2_final.mp4"]),
    ("etapa3", "🎵 Etapa 3 — Canción con lipsync", ["etapa3_cancion/cancion_final.mp4"]),
    ("etapa4", "🎬 Etapa 4 — Diálogos finales",   ["etapa4_dialogos/etapa4_final.mp4",
                                                   "etapa4_final/etapa4_final.mp4"]),
]
_VV_FINAL_REL = "VIDEO_FINAL.mp4"


def _vv_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def _vv_ok(path):
    try:
        return bool(path) and os.path.isfile(path) and os.path.getsize(path) > 10_000
    except Exception:
        return False

def _vv_finales(video_dir):
    """→ {'etapa2': ruta|None, 'etapa3': ..., 'etapa4': ..., 'final': ...}"""
    estado = _vv_json(os.path.join(video_dir, "estado.json"))
    out = {}
    for key, _titulo, rels in _VV_ETAPAS:
        cand = []
        v = (estado.get(key, {}) or {}).get("video_final", "")
        if v:
            cand.append(v)
        cand += [os.path.join(video_dir, r) for r in rels]
        out[key] = next((c for c in cand if _vv_ok(c)), None)
    cand = []
    if estado.get("video_final"):
        cand.append(estado["video_final"])
    cand.append(os.path.join(video_dir, _VV_FINAL_REL))
    out["final"] = next((c for c in cand if _vv_ok(c)), None)
    return out

def _vv_proyectos():
    """Carpetas de video (más recientes primero)."""
    if not os.path.isdir(_VV_VIDEOS):
        return []
    dirs = [d for d in glob.glob(os.path.join(_VV_VIDEOS, "*")) if os.path.isdir(d)]
    def _mt(d):
        try: return os.path.getmtime(d)
        except Exception: return 0
    return sorted(dirs, key=_mt, reverse=True)

def _vv_actual():
    d = _vv_json(_VV_STATE).get("current_video_dir", "")
    return d if d and os.path.isdir(d) else ""

def _vv_choices():
    actual = _vv_actual()
    ch = []
    for d in _vv_proyectos():
        f = _vv_finales(d)
        marcas = " ".join(f"{n}{'✅' if f[k] else '·'}"
                          for k, n in (("etapa2", "E2"), ("etapa3", "E3"),
                                       ("etapa4", "E4"), ("final", "FINAL")))
        estrella = "⭐ " if os.path.realpath(d) == os.path.realpath(actual or "/__none__") else ""
        ch.append((f"{estrella}{os.path.basename(d)}   [{marcas}]", d))
    return ch

def _vv_default(choices):
    if not choices:
        return None
    actual = _vv_actual()
    for _lbl, d in choices:
        if actual and os.path.realpath(d) == os.path.realpath(actual):
            return d
    return choices[0][1]

def _vv_info(path):
    if not path:
        return "⏳ Todavía no existe este video."
    partes = []
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "default=noprint_wrappers=1:nokey=1", path],
                           capture_output=True, text=True, timeout=15)
        dur = float((r.stdout or "").strip())
        partes.append(f"⏱ {int(dur // 60)}:{int(dur % 60):02d}")
    except Exception:
        pass
    try:
        partes.append(f"💾 {os.path.getsize(path) / 1024 / 1024:.1f} MB")
        partes.append("🕒 " + time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path))))
    except Exception:
        pass
    return " · ".join(partes) + f"\n\n`{path}`"


# ── UI nativa del notebook ────────────────────────────────────
def _vv_build():
    ch0 = _vv_choices()
    v0 = _vv_default(ch0)

    dd_video = combo("📁 Video", [c[1] for c in ch0], value=v0 or "",
                     placeholder="ruta del video (⭐ = el que estás trabajando)")
    btn_ref = btn("🔄 Refrescar")
    resumen = md()

    # orden de widgets por etapa: (vídeo, info, ruta) — E2, E3, E4, FINAL
    comps = []
    titulos = [("etapa2", _VV_ETAPAS[0][1]), ("etapa3", _VV_ETAPAS[1][1]),
               ("etapa4", _VV_ETAPAS[2][1]), ("final", "🏆 VIDEO FINAL (todas las etapas unidas)")]
    for key, titulo in titulos:
        v = video_w()
        inf = md()
        ruta = path_label()
        comps += [v, inf, ruta]
        dd_video.observe(
            lambda _ch, k=key, _v=v, _i=inf, _r=ruta: _vv_actualizar(k, _v, _i, _r),
            names="value")

    def _vv_actualizar(key, v, inf, ruta):
        d = dd_video.value
        p = _vv_finales(d).get(key) if d and os.path.isdir(d) else None
        set_value(v, p)
        set_value(inf, _vv_info(p))
        set_value(ruta, p or "—")

    def _vv_cargar_todo():
        d = dd_video.value
        if not d or not os.path.isdir(d):
            set_value(resumen, "⚠️ No hay ningún video en la carpeta `videos`.")
        else:
            f = _vv_finales(d)
            hechos = sum(1 for v in f.values() if v)
            set_value(resumen, f"### 📁 {os.path.basename(d)} — videos terminados: **{hechos}/4**")

    def _vv_refrescar():
        ch = _vv_choices()
        vals = [c[1] for c in ch]
        update_dd(dd_video, vals, SKIP)
        val = dd_video.value if dd_video.value in vals else _vv_default(ch)
        set_value(dd_video, val)
        _vv_cargar_todo()

    dd_video.observe(lambda _ch: _vv_cargar_todo(), names="value")
    bind(btn_ref, _vv_refrescar)

    filas = []
    for (key, titulo), (v, inf, ruta) in zip(titulos, [comps[i:i + 3] for i in range(0, len(comps), 3)]):
        filas.append(accordion(titulo, col(v, inf, ruta),
                                open=(key in ("etapa3", "final"))))

    app = col(
        inject_css(),
        L("🎬 Videos terminados", "Solo los videos **finales** de cada etapa (sin fragmentos ni "
          "clips en proceso). No usa GPU: puedes verlos y descargarlos sin gastar horas.", kind="gt-title"),
        row(dd_video, btn_ref),
        resumen,
        *filas,
    )
    _vv_cargar_todo()
    return app, dd_video

demo_visor, _vv_dd = _vv_build()

# Si la UI principal ya está abierta, esta app entra como pestaña extra;
# si no, se muestra inline bajo la celda.
montar_extra("🎬 Visor de videos", demo_visor)
