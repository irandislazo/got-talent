# ═══════════════════════════════════════════════════════════════
# UI KIT — Base de widgets nativos del notebook (ipywidgets)
#
# Kit compartido por TODAS las interfaces del proyecto (UI principal
# y mini-apps). Todo es UI nativa del notebook: sin servidores web,
# sin puertos y sin enlaces externos. Las tareas largas se ejecutan
# en hilos de fondo para no bloquear el kernel.
# ═══════════════════════════════════════════════════════════════
import os
import re
import io
import threading
import traceback

import ipywidgets as W
from IPython.display import display

__all__ = [
    "W", "display", "SKIP", "inject_css", "md", "md_html", "L",
    "text", "code", "num", "dd", "combo", "chk", "radio", "slider",
    "selmulti", "btn", "upload", "out", "video_w", "audio_w", "img_w",
    "row", "col", "grid", "accordion", "tabs", "upload_paths",
    "upload_first", "upload_reset", "apply", "set_value", "update_dd",
    "task", "bind", "gallery", "Refresher", "auto_refresh",
    "montar_extra", "path_label", "card",
]

# ── Valor centinela: "no cambies este output" ─────────────────
class _Skip:
    def __repr__(self):
        return "<sin cambios>"
SKIP = _Skip()

# ── CSS global de las interfaces (se inyecta una vez por app) ─
GT_CSS = """
<style>
.gt-title  { font-size: 1.45em; font-weight: 700; color: #fff;
             background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);
             padding: 14px 20px; border-radius: 12px; }
.gt-sub    { color: #555; font-size: 0.92em; margin: 4px 0 10px 0; }
.gt-h      { font-weight: 700; font-size: 1.08em; margin: 2px 0 6px 0;
             color: #3a2a6b; border-bottom: 2px solid #d9d2f0; padding-bottom: 3px; }
.gt-note   { color: #666; font-size: 0.88em; margin: 4px 0; }
.gt-path   { font-family: monospace; font-size: 0.8em; color: #777;
             word-break: break-all; }
.gt-card   { background: #faf9ff; border: 1px solid #ded8f2;
             border-radius: 10px; padding: 10px 12px; margin: 6px 0; }
.gt-warn   { background: #0d2137; border-left: 4px solid #2575fc;
             border-radius: 6px; padding: 8px 12px; color: #7eb8f7;
             font-size: 0.9em; margin: 6px 0; }
.gt-cap    { font-size: 0.78em; color: #555; text-align: center;
             margin-top: 2px; word-break: break-word; }
.widget-label { font-weight: 600; }
</style>
"""

def inject_css():
    """Devuelve un HTML con el CSS del kit (colocarlo al inicio de la app)."""
    return W.HTML(GT_CSS)

# ── Markdown mínimo → HTML (negritas, código, títulos, listas) ─
def md_html(text):
    t = str(text if text is not None else "")
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?m)^###?\s*(.+)$", r"<b style='font-size:1.05em'>\1</b>", t)
    t = re.sub(r"(?m)^-\s+(.+)$", r"&nbsp;•&nbsp;\1", t)
    t = t.replace("\n", "<br>")
    return f"<div>{t}</div>"

def md(text=""):
    return W.HTML(md_html(text))

def L(title, note=None, kind="gt-h"):
    """Etiqueta de sección (título pequeño) o cabecera grande (kind='gt-title')."""
    inner = f"<div class='{kind}'>{title}</div>"
    if note:
        inner += f"<div class='gt-note'>{md_html(note)[5:-6]}</div>"
    return W.HTML(inner)

def path_label(path=""):
    return W.HTML(f"<div class='gt-path'>{path or '—'}</div>")

# ── Constructores de widgets ──────────────────────────────────
def text(label="", value="", placeholder="", rows=1):
    if rows > 1:
        return W.Textarea(
            value=value or "", placeholder=placeholder or "",
            description=label, rows=rows,
            layout=W.Layout(width="100%"),
        )
    return W.Text(
        value=value or "", placeholder=placeholder or "",
        description=label, layout=W.Layout(width="auto", min_width="220px"),
    )

def code(label="", value="", rows=15):
    return W.Textarea(
        value=value or "", description=label, rows=rows,
        layout=W.Layout(width="100%"),
        disabled=False,
    )

def out(label="", lines=3, mono=False):
    """Caja de estado (solo lectura). Equivale a los gr.Textbox(interactive=False)."""
    w = W.Textarea(
        value="", description=label, rows=lines,
        layout=W.Layout(width="100%"),
        disabled=True,
    )
    if mono:
        w.add_class("gt-mono")
    return w

def num(label="", value=0, integer=True, minimum=None, maximum=None):
    if integer:
        if minimum is not None and maximum is not None:
            return W.BoundedIntText(value=int(value), min=minimum, max=maximum,
                                    description=label, layout=W.Layout(min_width="170px"))
        return W.IntText(value=int(value), description=label,
                         layout=W.Layout(min_width="170px"))
    return W.FloatText(value=float(value), description=label,
                       layout=W.Layout(min_width="170px"))

def dd(label="", options=(), value=None, index=0):
    """Dropdown. options: [str] o [(label, value), ...]"""
    opts = list(options)
    w = W.Dropdown(description=label, layout=W.Layout(min_width="220px"))
    update_dd(w, opts, SKIP if value is None else value)
    if w.value is None and opts and w.index is None:
        try:
            w.index = index
        except Exception:
            pass
    return w

def combo(label="", options=(), value="", placeholder=""):
    """Combo que admite escribir un valor propio (equivale a allow_custom_value)."""
    return W.Combobox(
        value=value or "", placeholder=placeholder or "",
        options=[str(o) for o in options], description=label,
        ensure_option=False, layout=W.Layout(min_width="260px"),
    )

def chk(label="", value=False):
    return W.Checkbox(value=bool(value), description=label,
                      layout=W.Layout(min_width="200px"))

def radio(label="", options=(), value=None):
    opts = list(options)
    r = W.RadioButtons(options=opts, description=label,
                       layout=W.Layout(width="100%"))
    if value is not None:
        try:
            r.value = value
        except Exception:
            pass
    return r

def slider(label="", minimum=0, maximum=10, value=0, step=1):
    if isinstance(step, int) and isinstance(value, int):
        return W.IntSlider(minimum=minimum, maximum=maximum, value=value,
                           step=step, description=label, layout=W.Layout(min_width="220px"))
    return W.FloatSlider(minimum=float(minimum), maximum=float(maximum),
                         value=float(value), step=float(step), description=label,
                         layout=W.Layout(min_width="220px"))

def selmulti(label="", options=(), value=()):
    s = W.SelectMultiple(options=list(options), description=label,
                         rows=min(8, max(3, len(list(options)))),
                         layout=W.Layout(width="100%", min_width="260px"))
    try:
        s.value = tuple(value) if not isinstance(value, list) else value
    except Exception:
        pass
    return s

def btn(label="", primary=False, small=False, icon=""):
    b = W.Button(description=label, icon=icon,
                 button_style="primary" if primary else "",
                 layout=W.Layout(min_width=("70px" if small else "150px")),
                 tooltip=label)
    if small:
        b.add_class("gt-btn-sm")
    return b

def upload(label="", accept=None, multiple=False):
    u = W.FileUpload(accept=accept, multiple=multiple, description=label)
    u.add_class("gt-upload")
    return u

def video_w(path=None, height=None):
    w = W.Video(layout=W.Layout(width="100%",
                               **({"height": f"{height}px"} if height else {})))
    if path:
        set_value(w, path)
    return w

def audio_w(path=None):
    w = W.Audio(layout=W.Layout(width="100%"))
    if path:
        set_value(w, path)
    return w

_IMG_FMT = {"png": "png", "jpg": "jpg", "jpeg": "jpeg", "gif": "gif",
            "webp": "png", "bmp": "png"}
_AUD_FMT = {"wav": "wav", "mp3": "mp3", "m4a": "mp4", "mp4": "mp4",
            "flac": "wav", "ogg": "ogg", "aac": "mp4"}
_VID_FMT = {"mp4": "mp4", "mov": "mov", "webm": "webm", "mkv": "avi",
            "avi": "avi"}

def _fmt_of(path, table, default):
    return table.get(str(path).rsplit(".", 1)[-1].lower(), default) if path else default

def _read_bytes(path):
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    return b""

def img_w(path=None, height=None):
    w = W.Image(format="png",
                layout=W.Layout(**({"height": f"{height}px"} if height else {})))
    if path:
        set_value(w, path)
    return w

# ── Contenedores ──────────────────────────────────────────────
def row(*children, weights=None):
    kids = [c for c in children if c is not None]
    if weights:
        for c, f in zip(kids, weights):
            if c.layout:
                c.layout.flex = f"{f} 1 160px"
                c.layout.min_width = "150px"
    return W.Box(children=kids,
                 layout=W.Layout(display="flex", flex_flow="row wrap",
                                 width="100%", margin="4px 0"))

def col(*children, gap=4):
    return W.VBox(children=[c for c in children if c is not None],
                  layout=W.Layout(width="100%", margin=f"{gap}px 0"))

def grid(children, cols=4, gap="8px"):
    kids = [c for c in children if c is not None]
    return W.GridBox(
        children=kids,
        layout=W.Layout(
            width="100%", grid_gap=gap,
            grid_template_columns=f"repeat({cols}, minmax(140px, 1fr))",
        ),
    )

def card(*children, title=None):
    inner = list(children)
    if title:
        inner.insert(0, L(title))
    box = W.VBox(children=inner,
                 layout=W.Layout(width="100%", margin="4px 0"))
    box.add_class("gt-card")
    return box

def accordion(title, *children, open=True):
    a = W.Accordion(children=[W.VBox(children=list(children),
                                     layout=W.Layout(width="100%"))])
    a.titles = (title,)
    a.selected_index = 0 if open else None
    return a

def tabs(*pairs):
    """pairs: [(título, widget), ...]"""
    t = W.Tab(children=[p[1] for p in pairs])
    t.titles = [p[0] for p in pairs]
    return t

# ── Subida de archivos → rutas en disco ──────────────────────
_UPLOAD_DIR = "/tmp/gt_uploads"

def upload_paths(u):
    """FileUpload → lista de rutas en disco (el contenido se guarda en /tmp)."""
    if u is None:
        return []
    val = getattr(u, "value", None)
    items = []
    if isinstance(val, dict):          # ipywidgets 7: {nombre: {content,...}}
        items = list(val.values())
    elif isinstance(val, (list, tuple)):   # ipywidgets 8: [{name, content,...}]
        items = list(val)
    out = []
    for it in items:
        if not it or not isinstance(it, dict):
            continue
        name = it.get("name") or "subida"
        content = it.get("content")
        if content is None:
            meta = it.get("metadata") or {}
            name = meta.get("name", name)
            content = it.get("content", b"")
        os.makedirs(_UPLOAD_DIR, exist_ok=True)
        safe = os.path.basename(str(name))
        p = os.path.join(_UPLOAD_DIR, safe)
        with open(p, "wb") as f:
            f.write(content or b"")
        out.append(p)
    return out

def upload_first(u):
    ps = upload_paths(u)
    return ps[0] if ps else None

def upload_reset(u):
    try:
        u.value = () if isinstance(u.value, (tuple, list)) else {}
        u._counter = 0
    except Exception:
        pass

# ── Asignación de resultados a widgets ────────────────────────
def set_value(w, v):
    """Asigna un valor a un widget de texto/estado/media/opciones/galería."""
    try:
        if v is SKIP:
            return
        if hasattr(w, "_gt_gal"):           # galería del kit
            w.value = v if v else ()
            return
        if isinstance(w, (W.Image, W.Video, W.Audio)):
            if v is None:
                w.value = b""
            elif isinstance(v, bytes):
                w.value = v
            elif isinstance(v, str) and re.match(r"^https?://", v):
                w.value = v
            elif isinstance(v, str):
                w.value = _read_bytes(v)
            else:
                w.value = b""
            if isinstance(w, W.Image):
                w.format = _fmt_of(v, _IMG_FMT, "png")
            elif isinstance(w, W.Audio):
                w.format = _fmt_of(v, _AUD_FMT, "wav")
            else:
                w.format = _VID_FMT.get(_fmt_of(v, _VID_FMT, "mp4"), "mp4")
        elif isinstance(w, (W.Textarea, W.Text, W.Label, W.HTML)):
            w.value = "" if v is None else str(v)
        elif isinstance(w, W.Dropdown):
            if v is not None:
                w.value = v
        elif isinstance(w, W.Combobox):
            if v is not None:
                w.value = str(v)
        elif isinstance(w, W.SelectMultiple):
            if v is not None:
                w.value = list(v) if isinstance(v, (list, tuple)) else [v]
        else:
            if v is not None:
                w.value = v
    except Exception:
        traceback.print_exc()

def apply(w, v):
    set_value(w, v)

def update_dd(w, options, value=SKIP):
    """Refresca las opciones de un Dropdown/Combobox/SelectMultiple."""
    opts = list(options) if options is not None else []
    try:
        if isinstance(w, W.Combobox):
            w.options = [str(o[1] if isinstance(o, tuple) else o) for o in opts] \
                if opts and isinstance(opts[0], tuple) else [str(o) for o in opts]
        elif isinstance(w, W.SelectMultiple):
            pairs = [(o[0], o[1]) if isinstance(o, tuple) else (str(o), o)
                     for o in opts]
            w.options = pairs
            w.value = []
        else:
            pairs = [(o[0], o[1]) if isinstance(o, tuple) else (str(o), o)
                     for o in opts]
            w.options = pairs
        if value is not SKIP and value is not None:
            try:
                w.value = value
            except Exception:
                if not isinstance(w, (W.Combobox,)):
                    try:
                        w.index = 0 if w.options else None
                    except Exception:
                        pass
        elif value is None and not isinstance(w, W.SelectMultiple):
            pass
    except Exception:
        traceback.print_exc()

# ── Tareas en segundo plano ───────────────────────────────────
def _dispatch(outputs, res):
    if not outputs:
        return
    outs = list(outputs)
    if len(outs) == 1:
        values = (res,)
    else:
        values = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    for w, v in zip(outs, values):
        set_value(w, v)

def _run_gen(fn, outputs):
    """Ejecuta fn; si es un generador, aplica cada valor intermedio (progreso)."""
    res = fn()
    if hasattr(res, "__next__"):
        last = None
        for step in res:
            _dispatch(outputs, step)
            last = step
        return last
    return res

def task(fn, outputs=(), after=()):
    """
    Lanza fn en un hilo de fondo y aplica su resultado a `outputs`
    (un widget o una lista; si la lista tiene >1, fn devuelve tupla).
    `after`: lista de callables que se ejecutan después (encadenadas).
    """
    def _run():
        try:
            res = _run_gen(fn, list(outputs) if outputs else [])
            _dispatch(list(outputs) if outputs else [], res)
        except Exception as e:
            traceback.print_exc()
            if outputs:
                first = list(outputs)[0]
                if isinstance(first, (W.Textarea, W.Text, W.HTML, W.Label)):
                    set_value(first, f"❌ {e}")
        for a in (after or ()):
            try:
                a()
            except Exception as e:
                traceback.print_exc()
    threading.Thread(target=_run, daemon=True).start()
    return None

def bind(button, fn, outputs=(), after=()):
    """Conecta un botón con un handler en segundo plazo (deshabilita el botón mientras corre)."""
    def _cb(_):
        def _run():
            prev = button.tooltip
            button.disabled = True
            try:
                res = _run_gen(fn, list(outputs) if outputs else [])
                _dispatch(list(outputs) if outputs else [], res)
            except Exception as e:
                traceback.print_exc()
                if outputs:
                    first = list(outputs)[0]
                    if isinstance(first, (W.Textarea, W.Text, W.HTML, W.Label)):
                        set_value(first, f"❌ {e}")
            finally:
                button.disabled = False
                button.tooltip = prev
            for a in (after or ()):
                try:
                    a()
                except Exception as e:
                    traceback.print_exc()
        threading.Thread(target=_run, daemon=True).start()
    button.on_click(_cb)

# ── Galería de imágenes con selección ─────────────────────────
_THUMB_DIR = "/tmp/gt_thumbs"

def _thumb(path, width=320):
    """Miniatura cacheada; devuelve (ruta_thumb, es_imagen)."""
    if not path or not os.path.exists(path):
        return None
    if not path.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        return None
    try:
        from PIL import Image
        os.makedirs(_THUMB_DIR, exist_ok=True)
        h = hash(os.path.abspath(path)) % 10**9
        dst = os.path.join(_THUMB_DIR, f"{h}_{os.path.basename(path)}")
        if not os.path.exists(dst):
            im = Image.open(path).convert("RGB")
            im.thumbnail((width, width * 2))
            im.save(dst, "JPEG", quality=82)
        return dst
    except Exception:
        return path

class gallery:
    """Galería de imágenes (path, caption). on_pick(caption) al pulsar el botón."""
    def __init__(self, items=(), cols=4, thumb=320, on_pick=None,
                 pick_label="Elegir"):
        self.cols, self.thumb_px = cols, thumb
        self.on_pick, self.pick_label = on_pick, pick_label
        self._items = []
        self._gt_gal = True
        self.box = W.GridBox(layout=W.Layout(
            width="100%", grid_gap="8px",
            grid_template_columns=f"repeat({cols}, minmax(120px, 1fr))"))
        self.refresh(items)

    @property
    def value(self):
        return self._items

    @value.setter
    def value(self, items):
        self.refresh(items if items else ())

    def refresh(self, items=()):
        self._items = list(items or ())
        cells = []
        for it in items or ():
            path, cap = (it if isinstance(it, (tuple, list)) else (it, ""))
            thumbp = _thumb(path, self.thumb_px)
            parts = []
            if thumbp:
                parts.append(W.Image(value=_read_bytes(thumbp), format="jpg",
                                     layout=W.Layout(width="auto", max_width="100%")))
            elif path and os.path.exists(str(path)):
                parts.append(W.Image(value=_read_bytes(str(path)),
                                     format=_fmt_of(path, _IMG_FMT, "png"),
                                     layout=W.Layout(width="auto", max_width="100%")))
            if cap:
                parts.append(W.HTML(f"<div class='gt-cap'>{cap}</div>"))
            if self.on_pick and cap:
                b = btn(self.pick_label or "Elegir", small=True)
                b.on_click(lambda _e, c=cap: self.on_pick(c))
                parts.append(b)
            cells.append(W.VBox(children=parts,
                                 layout=W.Layout(min_width="110px", margin="2px")))
        self.box.children = cells

    @property
    def children(self):
        return self.box.children

    def _repr_mimebundle_(self, **kw):
        return self.box._repr_mimebundle_(**kw)

# ── Secciones dinámicas re-ejecutables ────────────────────────
class Refresher(W.VBox):
    """Contenedor cuya lista de widgets se reconstruye llamando .refresh()."""
    def __init__(self, builder, **kw):
        self._builder = builder
        super().__init__(children=(), layout=W.Layout(width="100%"), **kw)
        self.refresh()

    def refresh(self):
        try:
            kids = self._builder()
        except Exception as e:
            traceback.print_exc()
            kids = [md(f"❌ {e}")]
        self.children = [c for c in (kids or []) if c is not None]

# ── Refresco periódico (logs, progreso) ───────────────────────
_TIMERS = {}

def auto_refresh(interval, fn, *widgets, key=None):
    """Hilo demonio que llama fn() cada `interval` s y aplica el resultado."""
    key = key or str(id(widgets and widgets[0]))
    stop = threading.Event()
    _TIMERS[key] = stop

    def _loop():
        while not stop.wait(interval):
            try:
                res = fn()
                if widgets:
                    _dispatch(list(widgets), res)
            except Exception:
                pass

    threading.Thread(target=_loop, daemon=True).start()

def stop_auto_refresh(key=None):
    if key:
        ev = _TIMERS.pop(key, None)
        if ev:
            ev.set()
    else:
        for ev in list(_TIMERS.values()):
            ev.set()
        _TIMERS.clear()

def _user_ns():
    """Namespace del usuario (notebook) si existe; si no, el de __main__."""
    try:
        ip = get_ipython()  # noqa: F821
        if ip is not None:
            return ip.user_ns
    except Exception:
        pass
    import __main__ as _m
    return vars(_m)

def montar_extra(titulo, widget):
    """
    Si la UI principal ya está construida (variable global `_main_tabs` en el
    namespace del notebook), añade el widget como pestaña extra; si no, lo
    muestra inline. Devuelve True si se montó como pestaña.
    """
    try:
        tabs = _user_ns().get("_main_tabs")
    except Exception:
        tabs = None
    if tabs is None or not isinstance(tabs, W.Tab):
        display(widget)
        return False
    kids = list(tabs.children)
    if widget in kids:
        return True
    tabs.children = kids + [widget]
    tabs.titles = list(tabs.titles) + [titulo]
    return True
