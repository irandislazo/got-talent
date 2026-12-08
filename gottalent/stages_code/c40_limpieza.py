# ═══════════════════════════════════════════════════════════════
# CELDA 19 (v2 con UI): 🧹 LIMPIEZA DE VIDEOS Y PLANTILLAS — TÚ DECIDES QUÉ BORRAR
#
# - Lista cada VIDEO (proyecto) y cada PLANTILLA con su tamaño real, fecha y estado.
# - Marcas lo que quieras eliminar; nada se borra hasta que confirmes.
# - Solo toca carpetas que cuelgan directamente de /videos y /plantillas.
#   NO toca: sd-cli, qwen-tts, modelos (para eso está el limpiador de Qwen-Image), LTX.
# - ⚠️ Las plantillas guardan TUS imágenes de jueces, voces y reacciones: no se pueden regenerar.
#   Por eso, para borrar una plantilla hay que marcar además una casilla de aviso.
# - Independiente: se muestra bajo la celda o como pestaña extra de la UI principal.
# - UI 100% nativa del notebook (ipywidgets): sin servidores, puertos ni enlaces externos.
# ═══════════════════════════════════════════════════════════════
import os, re, json, shutil, time

try:
    from gottalent.ui_kit import *
except ImportError:
    from ui_kit import *   # notebook: ui_kit.py en la misma carpeta

_OUT   = globals().get("OUTPUT_DIR") or "/kaggle/working/VideoAutomationProject"
_VID   = os.path.realpath(globals().get("VIDEOS_DIR") or f"{_OUT}/videos")
_TPL   = os.path.realpath(globals().get("PLANTILLAS_DIR") or f"{_OUT}/plantillas")
_UIST  = os.path.join(_OUT, "ui_state.json")

# NOTA: los nombres que otra celda del notebook puede redefinir (_fmt, _escanear,
# _disk_html, _updates, ui_*, widgets…) se capturan como argumentos por defecto con el
# MISMO nombre: el cuerpo funciona igual, pero siempre usa los objetos de esta celda.

def _fmt(n: int) -> str:
    return f"{n/1024**3:.2f} GB" if n >= 1024**3 else f"{n/1024**2:.0f} MB"

def _free(path: str) -> float:
    try:    return shutil.disk_usage(path).free / 1024**3
    except Exception: return float("nan")

def _dir_size(path: str) -> int:
    tot = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if not os.path.islink(fp):
                try: tot += os.path.getsize(fp)
                except OSError: pass
    return tot

def _activos():
    # (video_dir_activo, plantilla_activa) del notebook; si no existen, de ui_state.json
    v = globals().get("_CUR_VP_DIR") or ""
    t = globals().get("_CUR_TPL") or ""
    if not (v and t):
        try:
            st = json.load(open(_UIST, encoding="utf-8"))
            v = v or st.get("current_video_dir", "")
            t = t or st.get("current_template_slug", "")
        except Exception:
            pass
    return (os.path.realpath(v) if v else ""), t

def _subdirs(base: str):
    if not os.path.isdir(base):
        return []
    return [d for d in sorted(os.listdir(base)) if os.path.isdir(os.path.join(base, d)) and not d.startswith(".")]

def _escanear():
    # → (videos, plantillas): listas de dict(nombre, ruta, bytes, mtime, extra)
    vids, tpls = [], []
    for d in _subdirs(_VID):
        p = os.path.join(_VID, d)
        vids.append({"nombre": d, "ruta": p, "bytes": _dir_size(p), "mtime": os.path.getmtime(p),
                     "final": os.path.exists(os.path.join(p, "VIDEO_FINAL.mp4"))})
    for d in _subdirs(_TPL):
        p = os.path.join(_TPL, d)
        nombre = d
        try:
            nombre = json.load(open(os.path.join(p, "plantilla.json"), encoding="utf-8")).get("nombre", d)
        except Exception:
            pass
        tpls.append({"nombre": d, "visible": nombre, "ruta": p, "bytes": _dir_size(p), "mtime": os.path.getmtime(p)})
    vids.sort(key=lambda x: -x["mtime"])
    tpls.sort(key=lambda x: -x["bytes"])
    return vids, tpls

def _choices_v(vids, _activos=_activos, _fmt=_fmt):
    av, _ = _activos()
    out = []
    for v in vids:
        f = time.strftime("%Y-%m-%d %H:%M", time.localtime(v["mtime"]))
        tags = ("  🎞️ con VIDEO_FINAL" if v["final"] else "") + ("  🟢 VIDEO ACTIVO" if os.path.realpath(v["ruta"]) == av else "")
        out.append((f"{v['nombre']}  ·  {_fmt(v['bytes'])}  ·  {f}{tags}", v["nombre"]))
    return out

def _choices_t(tpls, _activos=_activos, _fmt=_fmt):
    _, at = _activos()
    out = []
    for t in tpls:
        tag = "  🟢 PLANTILLA ACTIVA" if t["nombre"] == at else ""
        etiqueta = t["nombre"] if t["visible"] == t["nombre"] else f"{t['visible']} ({t['nombre']})"
        out.append((f"{etiqueta}  ·  {_fmt(t['bytes'])}{tag}", t["nombre"]))
    return out

def _disk_html(_escanear=_escanear, _free=_free, _fmt=_fmt):
    vids, tpls = _escanear()
    return ("<div style='background:#10192b;border:1px solid #2a3a5c;border-radius:12px;padding:14px;"
            "color:#dbe4ff;font-size:0.95em;line-height:1.7'>"
            f"💾 <b>Libre en /kaggle/working:</b> {_free('/kaggle/working'):.2f} GB &nbsp;·&nbsp; "
            f"<b>/kaggle/tmp:</b> {_free('/kaggle/tmp'):.2f} GB<br>"
            f"🎬 <b>Videos:</b> {len(vids)} ({_fmt(sum(v['bytes'] for v in vids))}) &nbsp;·&nbsp; "
            f"📁 <b>Plantillas:</b> {len(tpls)} ({_fmt(sum(t['bytes'] for t in tpls))})"
            "</div>")

def _updates(_escanear=_escanear, _choices_v=_choices_v, _choices_t=_choices_t):
    vids, tpls = _escanear()
    return _choices_v(vids), _choices_t(tpls)

def _validar(sel_v, sel_t, _escanear=_escanear):
    # Revalida contra un escaneo nuevo: solo se borra lo que este escáner reconoce bajo /videos y /plantillas.
    vids, tpls = _escanear()
    mv = {v["nombre"]: v for v in vids}
    mt = {t["nombre"]: t for t in tpls}
    return ([("video", mv[n]) for n in (sel_v or []) if n in mv],
            [("plantilla", mt[n]) for n in (sel_t or []) if n in mt])

def ui_calcular(sel_v, sel_t, _validar=_validar, _fmt=_fmt):
    v, t = _validar(sel_v, sel_t)
    if not (v or t):
        return "Nada marcado."
    tot = sum(x["bytes"] for _, x in v + t)
    return f"Marcados: {len(v)} video(s) y {len(t)} plantilla(s) → se liberarían **{_fmt(tot)}**."

def _limpiar_ui_state(borrados_v, borrados_t):
    try:
        st = json.load(open(_UIST, encoding="utf-8"))
    except Exception:
        return
    ch = False
    if st.get("current_video_dir") and os.path.realpath(st["current_video_dir"]) in borrados_v:
        st["current_video_dir"] = ""; ch = True
    if st.get("current_template_slug") in borrados_t:
        st["current_template_slug"] = ""; ch = True
    if ch:
        json.dump(st, open(_UIST, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


# ── UI nativa del notebook (ipywidgets) ────────────────────────
_v0, _t0 = _escanear()

disco_html = W.HTML(_disk_html())
btn_ref = btn("🔄 Refrescar lista y espacio")
md_v = md("**🎬 Videos (proyectos)** — se borra la carpeta completa del video: imágenes, audios, clips y VIDEO_FINAL.")
cg_v = selmulti(options=_choices_v(_v0))
md_t = md("**📁 Plantillas** — ⚠️ contienen tus imágenes de jueces, voces y reacciones (no se regeneran).")
cg_t = selmulti(options=_choices_t(_t0))

calc_md = md("Nada marcado.")
btn_borrar = btn("🗑️ Eliminar los marcados…")
btn_borrar.button_style = "danger"          # variante "stop" del original
confirm_md = md("")
ack = chk("Entiendo que las plantillas marcadas se borran para siempre")
ack.layout.display = "none"                 # Checkbox(visible=False) del original
btn_si = btn("✅ Sí, eliminar definitivamente")
btn_si.button_style = "danger"              # variante "stop" del original
btn_no = btn("↩️ Cancelar")
confirm_box = col(confirm_md, ack, row(btn_si, btn_no))
confirm_box.layout.display = "none"         # Group(visible=False) del original
resultado = out("Resultado", lines=8)

def ui_pedir_confirmacion(sel_v, sel_t, _validar=_validar, _activos=_activos, _fmt=_fmt,
                          confirm_box=confirm_box, confirm_md=confirm_md, ack=ack):
    v, t = _validar(sel_v, sel_t)
    if not (v or t):
        confirm_box.layout.display = "none"
        set_value(confirm_md, "ℹ️ No has marcado nada.")
        ack.layout.display = "none"
        ack.value = False
        return
    av, at = _activos()
    lineas = []
    for _, x in v:
        act = "  ⚠️ **es el video activo**" if os.path.realpath(x["ruta"]) == av else ""
        lineas.append(f"- 🎬 `{x['nombre']}` — {_fmt(x['bytes'])}{act}")
    for _, x in t:
        act = "  ⚠️ **es la plantilla activa**" if x["nombre"] == at else ""
        lineas.append(f"- 📁 `{x['nombre']}` — {_fmt(x['bytes'])}{act}")
    texto = ("### ¿Eliminar definitivamente?\n" + "\n".join(lineas) +
             f"\n\n**Total a liberar: {_fmt(sum(x['bytes'] for _, x in v + t))}.** No se puede deshacer.")
    if t:
        texto += ("\n\n🚨 **Las plantillas contienen tus imágenes de jueces, voces y reacciones y NO se pueden "
                  "regenerar.** Marca la casilla de abajo para confirmar que quieres borrarlas.")
    confirm_box.layout.display = ""
    set_value(confirm_md, texto)
    ack.layout.display = "" if t else "none"
    ack.value = False

def ui_cancelar(*, confirm_box=confirm_box, confirm_md=confirm_md, ack=ack):
    confirm_box.layout.display = "none"
    set_value(confirm_md, "Cancelado. No se borró nada.")
    ack.layout.display = "none"
    ack.value = False

def ui_borrar(sel_v, sel_t, ack_plantillas,
              _validar=_validar, _VID=_VID, _TPL=_TPL, _fmt=_fmt, _free=_free,
              _disk_html=_disk_html, _updates=_updates, _limpiar_ui_state=_limpiar_ui_state,
              resultado=resultado, disco_html=disco_html,
              confirm_box=confirm_box, confirm_md=confirm_md, cg_v=cg_v, cg_t=cg_t, ack=ack):
    def _refrescar_listas():
        ch_v, ch_t = _updates()
        update_dd(cg_v, ch_v, [])
        update_dd(cg_t, ch_t, [])
    v, t = _validar(sel_v, sel_t)
    if t and not ack_plantillas:
        set_value(resultado, "⛔ Para borrar plantillas marca la casilla de aviso. No se borró nada.")
        set_value(disco_html, _disk_html())
        confirm_box.layout.display = ""      # la confirmación sigue visible
        # confirm_md y las dos listas quedan como estaban; casilla de aviso visible
        ack.layout.display = ""
        return
    if not (v or t):
        set_value(resultado, "ℹ️ No había nada válido que borrar.")
        set_value(disco_html, _disk_html())
        confirm_box.layout.display = "none"
        set_value(confirm_md, "")
        _refrescar_listas()
        ack.layout.display = "none"
        ack.value = False
        return
    antes = _free("/kaggle/working")
    res, liberado, bv, bt = [], 0, set(), set()
    for tipo, x in v + t:
        base = _VID if tipo == "video" else _TPL
        p = os.path.realpath(x["ruta"])
        if os.path.dirname(p) != base:                      # defensa: solo carpetas hijas directas
            res.append(f"⛔ Ruta no permitida, omitida: {x['nombre']}")
            continue
        try:
            shutil.rmtree(p)
            liberado += x["bytes"]
            (bv if tipo == "video" else bt).add(p if tipo == "video" else x["nombre"])
            res.append(f"🗑️ Borrado ({tipo}): {x['nombre']}  ({_fmt(x['bytes'])})")
        except Exception as e:
            res.append(f"❌ No se pudo borrar {x['nombre']}: {e}")
    _limpiar_ui_state(bv, bt)
    res += ["", f"✅ Liberado: {_fmt(liberado)}  ·  Libre ahora en /working: {_free('/kaggle/working'):.2f} GB "
                f"(antes {antes:.2f} GB)"]
    if bv or bt:
        res.append("ℹ️ Si borraste el video/plantilla activo, en la UI principal pulsa «📋 Listar» y elige otro (o crea uno nuevo).")
    try: log("[LIMPIEZA UI] " + " | ".join(r for r in res if r))
    except Exception: pass
    set_value(resultado, "\n".join(res))
    set_value(disco_html, _disk_html())
    confirm_box.layout.display = "none"
    set_value(confirm_md, "")
    _refrescar_listas()
    ack.layout.display = "none"
    ack.value = False

def ui_refrescar(_disk_html=_disk_html, _updates=_updates,
                 disco_html=disco_html, cg_v=cg_v, cg_t=cg_t, calc_md=calc_md):
    set_value(disco_html, _disk_html())
    ch_v, ch_t = _updates()
    update_dd(cg_v, ch_v, [])
    update_dd(cg_t, ch_t, [])
    set_value(calc_md, "Nada marcado.")

# recálculo de lo marcado al cambiar cualquier selección (cg_v/cg_t.change del original)
def _al_calcular(_ch=None, ui_calcular=ui_calcular, cg_v=cg_v, cg_t=cg_t, calc_md=calc_md):
    set_value(calc_md, ui_calcular(cg_v.value, cg_t.value))
cg_v.observe(_al_calcular, names="value")
cg_t.observe(_al_calcular, names="value")

bind(btn_borrar, lambda _f=ui_pedir_confirmacion, _v=cg_v, _t=cg_t: _f(_v.value, _t.value))
bind(btn_no, ui_cancelar)
bind(btn_si, lambda _f=ui_borrar, _v=cg_v, _t=cg_t, _a=ack: _f(_v.value, _t.value, _a.value))
bind(btn_ref, ui_refrescar)

demo_limpieza = col(
    inject_css(),
    L("🧹 Limpieza de videos y plantillas",
      "Marca lo que quieras eliminar. **Tú decides**: nada se borra hasta que confirmes.",
      kind="gt-title"),
    disco_html,
    btn_ref,
    md_v, cg_v,
    md_t, cg_t,
    calc_md,
    btn_borrar,
    confirm_box,
    resultado,
)

# Si la UI principal ya está abierta, esta app entra como pestaña extra;
# si no, se muestra inline bajo la celda.
montar_extra("🧹 Limpieza", demo_limpieza)
