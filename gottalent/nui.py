"""nui — interfaz nativa de Jupyter/Kaggle basada SOLO en ipywidgets.

Sin servidores web propios, sin túneles, sin puertos: todo viaja por el canal normal del kernel.
API declarativa (Blocks / Row / Column / Tab / Button / Textbox ... + eventos click/change/then,
generadores con yield, nui.update(), nui.render, Timer, State, Progress) para que cada celda de
la UI siga siendo igual de legible y funcione exactamente igual.
"""
import base64, hashlib, html as _html, inspect, io, mimetypes, os, re, shutil, subprocess
import tempfile, threading, time, traceback, uuid
import ipywidgets as W
from IPython.display import display as _display

UPLOAD_DIR = os.environ.get("NUI_UPLOAD_DIR", os.path.join(tempfile.gettempdir(), "nui_uploads"))
CACHE_DIR = os.path.join(tempfile.gettempdir(), "nui_cache")
MAX_INLINE_MB = float(os.environ.get("NUI_MAX_INLINE_MB", "100"))     # vídeo mayor → vista previa ligera
MAX_DOWNLOAD_MB = float(os.environ.get("NUI_MAX_DOWNLOAD_MB", "400"))  # descarga directa en el navegador
_VIDEO_EXT = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}
_IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

# ─────────────────────────────── API tipo "update / skip / Error" ───────────────────────────────
class Update(dict):
    """Cambios parciales de un componente (value, choices, visible, interactive, label...)."""

class _Skip:
    def __repr__(self): return "SKIP"
SKIP = _Skip()

def update(**kw): return Update(kw)
def skip(): return SKIP

class Error(Exception):
    """Error mostrado al usuario en la barra de estado."""

class SelectData:
    def __init__(self, index=None, value=None):
        self.index, self.value, self.selected = index, value, True

class Progress:
    def __init__(self, job=None): self._job = job
    def __call__(self, fraction=None, desc=None, total=None, unit=None):
        if self._job is not None:
            if isinstance(fraction, tuple) and len(fraction) == 2 and fraction[1]:
                fraction = fraction[0] / fraction[1]
            self._job.update(fraction, desc)
    def tqdm(self, it, desc=None, total=None, **_):
        try: n = total or len(it)
        except Exception: n = None
        for i, x in enumerate(it):
            self(i / n if n else None, desc); yield x

# ─────────────────────────────── contexto de construcción ───────────────────────────────
_PACE = float(os.environ.get("NUI_PACE", "0.03"))
def _pace():
    """Evita saturar el canal de salida del notebook (límite de mensajes/seg) al crear muchos widgets."""
    if _PACE > 0: time.sleep(_PACE)

def _lay(**kw):
    try: return W.Layout(**kw)
    except Exception:
        for k in ("gap", "grid_gap", "object_fit"): kw.pop(k, None)
        return W.Layout(**kw)

_TL = threading.local()
def _stack():
    if not hasattr(_TL, "s"): _TL.s = []
    return _TL.s
def _parent():
    s = _stack()
    return s[-1] if s else None
_LAST_BLOCKS = [None]
def _cur_blocks():
    for o in reversed(_stack()):
        if isinstance(o, Blocks): return o
        if isinstance(o, _RenderCtx): return o.blocks
    return _LAST_BLOCKS[0]

def _px(v):
    return f"{int(v)}px" if isinstance(v, (int, float)) else str(v)

def _flex(scale, min_width, default_min=160):
    if scale == 0: return "0 0 auto"
    s = 1 if scale is None else scale
    return f"{s} 1 {_px(min_width if min_width else default_min)}"

class _Layout:
    """Base de contenedores. .outer = widget que se añade al padre; .inner = donde van los hijos."""
    def __init__(self):
        _pace(); self._blocks = _cur_blocks(); self._kids = []; self._tabs = []
        if self._blocks is not None: self._blocks._layouts.append(self)
    def _flush(self):
        try:
            if self._tabs:
                self.outer.children = tuple(b for _, b in self._tabs)
                for i, (l, _) in enumerate(self._tabs): self.outer.set_title(i, l)
            elif self._kids: self.inner.children = tuple(self._kids)
        except Exception: traceback.print_exc()
    def _attach(self):
        p = _parent()
        if p is not None: p._add(self.outer, self)
    def _add(self, w, owner=None):
        if isinstance(self, Row) and owner is not None:
            sc, mw = getattr(owner, "scale", None), getattr(owner, "min_width", None)
            try: w.layout.flex = _flex(sc, mw, getattr(owner, "_default_min", 160))
            except Exception: pass
        self._kids.append(w)
    def __enter__(self):
        _stack().append(self); return self
    def __exit__(self, *a):
        s = _stack()
        if self in s:
            while s and s[-1] is not self: s.pop()
            if s: s.pop()
        self._flush()
        return False
    @property
    def visible(self): return self.outer.layout.display != "none"
    @visible.setter
    def visible(self, v): self.outer.layout.display = "flex" if v else "none"

class Row(_Layout):
    def __init__(self, equal_height=False, visible=True, **_):
        super().__init__()
        self.scale, self.min_width, self._default_min = None, None, 160
        self.outer = self.inner = W.HBox(layout=_lay(
            width="100%", flex_flow="row wrap", gap="8px",
            align_items="stretch" if equal_height else "flex-start"))
        self.outer.add_class("gt-row"); self._attach(); self.visible = visible

class Column(_Layout):
    def __init__(self, scale=None, min_width=None, visible=True, **_):
        super().__init__()
        self.scale, self.min_width, self._default_min = scale, min_width, 160
        self.outer = self.inner = W.VBox(layout=_lay(width="auto", gap="6px", min_width="0"))
        self.outer.add_class("gt-col"); self._attach(); self.visible = visible

class Group(_Layout):
    def __init__(self, visible=True, **_):
        super().__init__()
        self.scale, self.min_width = None, None
        self.outer = self.inner = W.VBox(layout=_lay(width="100%", gap="6px"))
        self.outer.add_class("gt-group"); self._attach(); self.visible = visible

class Accordion(_Layout):
    def __init__(self, label="", open=True, visible=True, **_):
        super().__init__()
        self.scale, self.min_width = None, None
        self.inner = W.VBox(layout=_lay(width="100%", gap="6px"))
        self.outer = W.Accordion(children=[self.inner], layout=_lay(width="100%"))
        self.outer.set_title(0, label)
        self.outer.selected_index = 0 if open else None
        self._attach(); self.visible = visible

class Tabs(_Layout):
    def __init__(self, selected=None, **_):
        super().__init__()
        self.scale, self.min_width = None, None
        self.outer = self.inner = W.Tab(layout=_lay(width="100%"))
        self._attach()
    def _add_tab(self, label, box):
        self._tabs.append((label, box))
    def _add(self, w, owner=None):            # hijo directo que no es Tab: se envuelve
        self._add_tab(" ", w)

class Tab(_Layout):
    def __init__(self, label="", **_):
        super().__init__()
        self.scale, self.min_width = None, None
        self.inner = self.outer = W.VBox(layout=_lay(width="100%", gap="6px", padding="6px 2px"))
        p = _parent()
        if isinstance(p, Tabs): p._add_tab(label, self.outer)
        elif p is not None: p._add(self.outer, self)

class _RenderCtx(_Layout):
    def __init__(self, blocks):
        self._blocks = blocks; self.blocks = blocks; self.scale = self.min_width = None
        self._kids = []; self._tabs = []
        self.inner = self.outer = W.VBox(layout=_lay(width="100%", gap="6px"))

# ─────────────────────────────── Markdown ───────────────────────────────
try:
    import markdown as _md
except Exception:
    _md = None

def _md_to_html(t):
    t = "" if t is None else str(t)
    if _md is not None:
        try: return _md.markdown(t, extensions=["tables", "fenced_code", "nl2br", "sane_lists"])
        except Exception: pass
    out, in_ul = [], False
    def inline(s):
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2" target="_blank">\1</a>', s)
    for ln in t.split("\n"):
        m = re.match(r"^(#{1,6})\s+(.*)", ln)
        if re.match(r"^\s*[-*]\s+", ln):
            if not in_ul: out.append("<ul>"); in_ul = True
            out.append("<li>" + inline(re.sub(r"^\s*[-*]\s+", "", ln)) + "</li>"); continue
        if in_ul: out.append("</ul>"); in_ul = False
        if m: out.append(f"<h{len(m.group(1))}>{inline(m.group(2))}</h{len(m.group(1))}>")
        elif re.match(r"^\s*(---+|\*\*\*+)\s*$", ln): out.append("<hr>")
        elif ln.strip() == "": out.append("")
        else: out.append(inline(ln) + "<br>")
    if in_ul: out.append("</ul>")
    return "\n".join(out)

# ─────────────────────────────── utilidades de archivos / media ───────────────────────────────
def _fmt_size(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB": return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024

class _FPath(str):
    """Ruta de archivo (str) con .name, compatible con handlers que esperan objeto de archivo."""
    @property
    def name(self): return str(self)

def _fp(p): return _FPath(p) if isinstance(p, str) else p

def _save_upload_item(name, content):
    d = os.path.join(UPLOAD_DIR, uuid.uuid4().hex[:10]); os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, os.path.basename(name) or "archivo")
    with open(dst, "wb") as f: f.write(bytes(content))
    return dst

def _uploader_items(val):
    """Normaliza FileUpload.value (ipywidgets 7 dict / 8 tuple) → [(nombre, bytes)]."""
    items = []
    if isinstance(val, dict):
        for k, v in val.items(): items.append((v.get("metadata", {}).get("name", k), v.get("content", b"")))
    else:
        for v in (val or ()): items.append((v["name"], v["content"]))
    return items

def _accept(types):
    if not types: return ""
    m = {"video": "video/*", "image": "image/*", "audio": "audio/*"}
    return ",".join(m.get(t, t) for t in types)

def _ffmpeg_thumb(path):
    os.makedirs(CACHE_DIR, exist_ok=True)
    h = hashlib.md5(f"{path}{os.path.getmtime(path)}".encode()).hexdigest()
    out = os.path.join(CACHE_DIR, h + ".jpg")
    if not os.path.exists(out):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.5", "-i", path, "-frames:v", "1",
                        "-vf", "scale=360:-2", out], timeout=60, check=False)
    return out if os.path.exists(out) else None

def _small_video(path):
    """Copia ligera (≤480p) para vídeos muy grandes; se cachea."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    h = hashlib.md5(f"{path}{os.path.getmtime(path)}".encode()).hexdigest()
    out = os.path.join(CACHE_DIR, h + "_prev.mp4")
    if not os.path.exists(out):
        tmp = out + ".part.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf", "scale=-2:480",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-c:a", "aac", "-b:a", "96k",
                        "-movflags", "+faststart", tmp], check=False)
        if os.path.exists(tmp): os.replace(tmp, out)
    return out if os.path.exists(out) else None

def _img_bytes(src, max_side=1280, fmt="PNG"):
    from PIL import Image
    if isinstance(src, (str, os.PathLike)): im = Image.open(src)
    elif hasattr(src, "save"): im = src
    else:
        import numpy as np; im = Image.fromarray(np.asarray(src))
    im.load()
    if max(im.size) > max_side: im.thumbnail((max_side, max_side))
    if fmt.upper() == "JPEG" and im.mode not in ("RGB", "L"): im = im.convert("RGB")
    b = io.BytesIO(); im.save(b, fmt, **({"quality": 85} if fmt.upper() == "JPEG" else {}))
    return b.getvalue()

# ─────────────────────────────── eventos ───────────────────────────────
class _Job:
    def __init__(self, blocks, name):
        self.blocks, self.name, self.row = blocks, name, None
        self.bar = W.FloatProgress(value=0, min=0, max=1, bar_style="info", layout=_lay(width="220px"))
        self.txt = W.HTML(f"⏳ {_html.escape(name)}…")
        self._ended, self._timer, self._desc, self._frac = False, None, None, None
        self._timer = threading.Timer(0.5, self._show); self._timer.daemon = True; self._timer.start()
    def _show(self):
        if self._ended or self.blocks is None: return
        self.row = W.HBox([self.bar, self.txt], layout=_lay(align_items="center", gap="8px"))
        self.blocks._job_add(self.row)
    def update(self, frac=None, desc=None):
        if desc is not None: self._desc = desc
        if frac is not None:
            try: self.bar.value = max(0.0, min(1.0, float(frac)))
            except Exception: pass
        self.txt.value = f"⏳ {_html.escape(self.name)} — {_html.escape(str(self._desc or ''))}" \
                         + (f" ({int(self.bar.value * 100)}%)" if frac is not None else "")
    def end(self):
        self._ended = True
        try: self._timer.cancel()
        except Exception: pass
        if self.row is not None and self.blocks is not None: self.blocks._job_del(self.row)

class Event:
    def __init__(self, fn, inputs=None, outputs=None, blocks=None, **kw):
        self.fn = fn
        self.inputs = [inputs] if isinstance(inputs, Component) else list(inputs or [])
        self.outputs = [outputs] if isinstance(outputs, Component) else list(outputs or [])
        self.blocks = blocks or _cur_blocks()
        self._next = []
        self._lock = threading.Lock()
        self._noqueue = kw.get("queue") is False
        self._quiet = kw.get("show_progress") == "hidden"
        for c in self.inputs: c._is_input = True

    def then(self, fn=None, inputs=None, outputs=None, **kw):
        ev = Event(fn, inputs, outputs, self.blocks, **kw); self._next.append((ev, False)); return ev
    def success(self, fn=None, inputs=None, outputs=None, **kw):
        ev = Event(fn, inputs, outputs, self.blocks, **kw); self._next.append((ev, True)); return ev

    def fire(self, data=None, wait=False):
        if wait: return self._run(data)
        threading.Thread(target=self._run, args=(data,), daemon=True).start()

    def _call(self, data):
        fn = self.fn
        if fn is None: return None
        args = [c.get() for c in self.inputs]
        try: params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError): params = None
        if params is None: return fn(*args)
        it, call_args, kw = iter(args), [], {}
        for p in params:
            if p.kind == p.VAR_POSITIONAL: call_args.extend(it); continue
            if p.kind == p.VAR_KEYWORD: continue
            if p.annotation is SelectData: call_args.append(data); continue
            if isinstance(p.default, Progress): kw[p.name] = Progress(self._job); continue
            try: call_args.append(next(it))
            except StopIteration: break
        return fn(*call_args, **kw)

    def _apply(self, res):
        outs = self.outputs
        if not outs: return
        vals = [res] if len(outs) == 1 else (list(res) if isinstance(res, (list, tuple)) else [res])
        vals += [SKIP] * (len(outs) - len(vals))
        for c, v in zip(outs, vals): c._apply(v)

    def _run(self, data=None):
        ok = True
        with self._lock:
            name = getattr(self.fn, "__name__", "") or "tarea"
            self._job = _Job(None if self._quiet else self.blocks, name)
            try:
                res = self._call(data)
                if inspect.isgenerator(res):
                    for r in res: self._apply(r)
                else: self._apply(res)
            except Error as e:
                ok = False
                if self.blocks: self.blocks._toast(str(e), "error")
            except BaseException as e:
                ok = False
                traceback.print_exc()
                if self.blocks: self.blocks._toast(f"{type(e).__name__}: {e}", "error")
            finally:
                self._job.end()
        for ev, only_ok in self._next:
            if only_ok and not ok: continue
            ev._run(None)
        return ok

# ─────────────────────────────── componentes ───────────────────────────────
class Component:
    _default_min = 160
    _always_interactive = True

    def __init__(self, label=None, value=None, visible=True, interactive=None, scale=None, min_width=None,
                 info=None, show_label=True, container=True, **_):
        _pace(); self._blocks = _cur_blocks()
        self.label, self.scale, self.min_width, self.info = label, scale, min_width, info
        self._show_label = show_label
        self.interactive = interactive
        self._is_input = False
        self._value = value
        self._handlers = {}
        self._muted = False
        self._lbl = W.HTML("", layout=_lay(margin="0 0 2px 0"))
        self._lbl.add_class("gt-label")
        self._info = W.HTML("")
        self._info.add_class("gt-info")
        self.box = W.VBox([], layout=_lay(width="100%", min_width="0"))
        self.box.add_class("gt-comp")
        self._refresh_label()
        self.visible = visible
        if self._blocks is not None: self._blocks._pending.append(self)

    # ---- layout
    def _mount(self, widgets_):
        parts = []
        if self.label and self._show_label and not getattr(self, "_label_inside", False): parts.append(self._lbl)
        parts += list(widgets_)
        if self.info: parts.append(self._info)
        self.box.children = tuple(parts)
        p = _parent()
        if p is not None: p._add(self.box, self)

    def _refresh_label(self):
        self._lbl.value = f"<b>{_html.escape(str(self.label))}</b>" if self.label else ""
        self._info.value = f"<small>{_html.escape(str(self.info))}</small>" if self.info else ""

    @property
    def visible(self): return self.box.layout.display != "none"
    @visible.setter
    def visible(self, v): self.box.layout.display = "flex" if v else "none"

    # ---- valor
    @property
    def value(self): return self.get()
    @value.setter
    def value(self, v): self.set(v)
    def get(self): return self._value
    def set(self, v, user=False):
        old = self._value
        self._value = v
        self._push(v)
        if user: self._emit("input"); self._emit("change")
        elif old != v: self._emit("change")
    def _push(self, v): pass

    def _apply(self, v):
        if v is SKIP: return
        if isinstance(v, Update): self._update(**v)
        else: self.set(v)

    def _update(self, **kw):
        if "label" in kw: self.label = kw.pop("label"); self._refresh_label(); self._relabel()
        if "info" in kw: self.info = kw.pop("info"); self._refresh_label()
        if "visible" in kw: self.visible = bool(kw.pop("visible"))
        if "interactive" in kw: self.interactive = kw.pop("interactive"); self._set_interactive()
        extra = {k: kw.pop(k) for k in list(kw) if k != "value"}
        self._update_extra(**extra)
        if "value" in kw: self.set(kw["value"])
    def _update_extra(self, **kw): pass
    def _relabel(self): pass
    def _set_interactive(self): pass
    def _finalize(self): pass

    # ---- eventos
    def _on(self, kind, fn, inputs=None, outputs=None, **kw):
        ev = Event(fn, inputs, outputs, self._blocks, **kw)
        self._handlers.setdefault(kind, []).append(ev)
        if kind in ("input", "submit", "blur", "upload"): self._is_input = True
        return ev
    def _emit(self, kind, data=None):
        for ev in list(self._handlers.get(kind, [])): ev.fire(data)

    def click(self, fn=None, inputs=None, outputs=None, **kw): return self._on("click", fn, inputs, outputs, **kw)
    def change(self, fn=None, inputs=None, outputs=None, **kw): return self._on("change", fn, inputs, outputs, **kw)
    def input(self, fn=None, inputs=None, outputs=None, **kw): return self._on("input", fn, inputs, outputs, **kw)
    def select(self, fn=None, inputs=None, outputs=None, **kw): return self._on("select", fn, inputs, outputs, **kw)
    def release(self, fn=None, inputs=None, outputs=None, **kw): return self._on("release", fn, inputs, outputs, **kw)
    def submit(self, fn=None, inputs=None, outputs=None, **kw): return self._on("submit", fn, inputs, outputs, **kw)
    def blur(self, fn=None, inputs=None, outputs=None, **kw): return self._on("blur", fn, inputs, outputs, **kw)
    def upload(self, fn=None, inputs=None, outputs=None, **kw): return self._on("upload", fn, inputs, outputs, **kw)
    def clear(self, fn=None, inputs=None, outputs=None, **kw): return self._on("clear", fn, inputs, outputs, **kw)

    def render(self):
        p = _parent()
        if p is not None: p._add(self.box, self)
        return self


class State(Component):
    def __init__(self, value=None, **_):
        self._blocks = _cur_blocks(); self._value = value; self._handlers = {}; self._is_input = False
        self._muted = False
    def _update(self, **kw):
        if "value" in kw: self.set(kw["value"])


class Markdown(Component):
    def __init__(self, value="", label=None, visible=True, **kw):
        super().__init__(label=None, value=value, visible=visible, **kw)
        self.w = W.HTML(_md_to_html(value)); self.w.add_class("gt-md")
        self._mount([self.w])
    def _push(self, v): self.w.value = _md_to_html(v)

class HTML(Component):
    def __init__(self, value="", label=None, visible=True, **kw):
        super().__init__(label=label, value=value, visible=visible, **kw)
        self.w = W.HTML("" if value is None else str(value))
        self._mount([self.w])
    def _push(self, v): self.w.value = "" if v is None else str(v)


class Textbox(Component):
    def __init__(self, label=None, value="", lines=1, max_lines=None, placeholder=None, type="text",
                 interactive=None, visible=True, **kw):
        super().__init__(label=label, value="" if value is None else value, visible=visible,
                         interactive=interactive, **kw)
        self.lines, self.max_lines, self.type = lines or 1, max_lines, type
        ph = placeholder or ""
        lay = _lay(width="100%")
        if type == "password": self.w = W.Password(value=str(self._value), placeholder=ph, layout=lay)
        elif self.lines > 1: self.w = W.Textarea(value=str(self._value), placeholder=ph, rows=self.lines, layout=lay)
        else: self.w = W.Text(value=str(self._value), placeholder=ph, layout=lay)
        self.w.continuous_update = True
        self.ro = W.HTML("", layout=_lay(width="100%"))
        self.ro.add_class("gt-ro")
        self._ro_render(self._value)
        self.w.observe(self._on_w, names="value")
        self._mode_ro = False
        self._mount([self.w, self.ro])
        self._show_mode(interactive is False)
        if hasattr(self.w, "on_submit") and self.lines <= 1:
            try: self.w.on_submit(lambda _: self._emit("submit"))
            except Exception: pass

    def _ro_render(self, v):
        mh = f"max-height:{int(self.max_lines * 1.5)}em;" if self.max_lines else \
             (f"max-height:{int(max(self.lines, 1) * 1.5)}em;" if self.lines > 1 else "")
        minh = f"min-height:{int(self.lines * 1.4)}em;" if self.lines > 1 else ""
        # column-reverse: el scroll queda anclado al final (como una consola)
        self.ro.value = (f"<div class='gt-ro-box' style='{mh}{minh}overflow:auto;display:flex;flex-direction:column-reverse;'>"
                         f"<pre style='white-space:pre-wrap;word-break:break-word;margin:0;font:inherit;'>"
                         f"{_html.escape('' if v is None else str(v))}</pre></div>")
    def _show_mode(self, ro):
        self._mode_ro = ro
        self.w.layout.display = "none" if ro else "flex"
        self.ro.layout.display = "flex" if ro else "none"
    def _on_w(self, ch):
        if self._muted: return
        new = ch["new"]
        if new == self._value: return
        self._value = new; self._ro_render(new)
        self._emit("input"); self._emit("change")
    def _push(self, v):
        s = "" if v is None else str(v)
        self._muted = True
        try: self.w.value = s
        finally: self._muted = False
        self._ro_render(s)
    def get(self): return "" if self._value is None else self._value
    def _set_interactive(self): self._show_mode(self.interactive is False)
    def _finalize(self):
        if self.interactive is None and not self._is_input and not self._handlers: self._show_mode(True)
    def _update_extra(self, **kw):
        if "placeholder" in kw: self.w.placeholder = kw["placeholder"] or ""
        if "lines" in kw: self.lines = kw["lines"]; self._ro_render(self._value)
    def _relabel(self): self._mount([self.w, self.ro]) if False else None


class Code(Textbox):
    def __init__(self, label=None, value="", language=None, lines=5, interactive=None, **kw):
        super().__init__(label=label, value=value, lines=max(lines or 5, 2), interactive=interactive, **kw)
        self.w.add_class("gt-code"); self.ro.add_class("gt-code")
    def _finalize(self):
        if self.interactive is None and not self._is_input and not self._handlers: self._show_mode(True)


class Number(Component):
    def __init__(self, label=None, value=None, precision=None, minimum=None, maximum=None, step=1, **kw):
        super().__init__(label=label, value=value, **kw)
        self.precision, self.minimum, self.maximum = precision, minimum, maximum
        self._int = precision == 0 or (precision is None and isinstance(value, int) and not isinstance(value, bool))
        v = 0 if value is None else value
        lay = _lay(width="100%")
        if self._int:
            self.w = (W.BoundedIntText(value=int(v), min=minimum if minimum is not None else -10**12,
                                       max=maximum if maximum is not None else 10**12, layout=lay)
                      if (minimum is not None or maximum is not None) else W.IntText(value=int(v), layout=lay))
        else:
            self.w = (W.BoundedFloatText(value=float(v), min=minimum if minimum is not None else -1e12,
                                         max=maximum if maximum is not None else 1e12, step=0.1, layout=lay)
                      if (minimum is not None or maximum is not None) else W.FloatText(value=float(v), step=0.1, layout=lay))
        self._value = self._cv(v)
        self.w.observe(self._on_w, names="value")
        self._mount([self.w])
    def _cv(self, v):
        if v is None: return None
        v = float(v)
        if self.precision is not None and self.precision > 0: v = round(v, self.precision)
        return int(v) if self._int else v
    def _on_w(self, ch):
        if self._muted: return
        nv = self._cv(ch["new"])
        if nv == self._value: return
        self._value = nv; self._emit("input"); self._emit("change")
    def _push(self, v):
        self._muted = True
        try: self.w.value = (0 if v is None else (int(v) if self._int else float(v)))
        finally: self._muted = False
        self._value = self._cv(v)
    def _set_interactive(self): self.w.disabled = self.interactive is False


class Slider(Component):
    def __init__(self, minimum=0, maximum=100, value=None, step=None, label=None, **kw):
        super().__init__(label=label, value=minimum if value is None else value, **kw)
        isint = all(isinstance(x, int) for x in (minimum, maximum, self._value)) and (step is None or isinstance(step, int))
        cls = W.IntSlider if isint else W.FloatSlider
        self.w = cls(value=self._value, min=minimum, max=maximum, step=step or (1 if isint else 0.01),
                     continuous_update=False, layout=_lay(width="95%"))
        self.w.observe(self._on_w, names="value")
        self._mount([self.w])
    def _on_w(self, ch):
        if self._muted: return
        self._value = ch["new"]; self._emit("input"); self._emit("change"); self._emit("release")
    def _push(self, v):
        self._muted = True
        try: self.w.value = v
        finally: self._muted = False
    def _update_extra(self, **kw):
        if "minimum" in kw: self.w.min = kw["minimum"]
        if "maximum" in kw: self.w.max = kw["maximum"]
    def _set_interactive(self): self.w.disabled = self.interactive is False


class Checkbox(Component):
    _label_inside = True
    def __init__(self, label=None, value=False, **kw):
        super().__init__(label=label, value=bool(value), **kw)
        self.w = W.Checkbox(value=bool(value), description=str(label or ""), indent=False,
                            layout=_lay(width="auto"))
        self.w.style.description_width = "initial" if hasattr(self.w, "style") else None
        self.w.observe(self._on_w, names="value")
        self._mount([self.w])
    def _on_w(self, ch):
        if self._muted: return
        self._value = bool(ch["new"]); self._emit("input"); self._emit("change")
    def _push(self, v):
        self._muted = True
        try: self.w.value = bool(v)
        finally: self._muted = False
        self._value = bool(v)
    def _relabel(self): self.w.description = str(self.label or "")
    def _set_interactive(self): self.w.disabled = self.interactive is False


def _norm_choices(ch):
    out = []
    for c in (ch or []):
        if isinstance(c, (tuple, list)) and len(c) == 2: out.append((str(c[0]), c[1]))
        else: out.append((str(c), c))
    return out

class _Choice(Component):
    _custom = False
    def _init_choice(self, choices, value):
        self.choices = _norm_choices(choices)
        self._value = value
    def _find(self, v):
        for i, (_, val) in enumerate(self.choices):
            if val == v or (isinstance(v, str) and str(val) == v): return i
        return None
    def _sync_widget(self):
        self._muted = True
        try:
            self.w.options = [l for l, _ in self.choices]
            i = self._find(self._value)
            self.w.index = i
        finally: self._muted = False
    def _on_w(self, ch):
        if self._muted: return
        i = self.w.index
        nv = self.choices[i][1] if i is not None and i < len(self.choices) else None
        if nv == self._value: return
        self._value = nv; self._emit("input"); self._emit("change")
    def _push(self, v):
        if v is not None and self._find(v) is None:
            if self._custom or True: self.choices.append((str(v), v))
        self._value = v; self._sync_widget()
    def _update_extra(self, **kw):
        if "choices" in kw:
            self.choices = _norm_choices(kw["choices"])
            if self._value is not None and self._find(self._value) is None:
                if self._custom: self.choices.append((str(self._value), self._value))
                else: self._value = None
            self._sync_widget()
    def _set_interactive(self): self.w.disabled = self.interactive is False

class Dropdown(_Choice):
    def __init__(self, choices=None, value=None, label=None, allow_custom_value=False, multiselect=False, **kw):
        super().__init__(label=label, **kw)
        self._custom = allow_custom_value
        self._init_choice(choices, value)
        self.w = W.Dropdown(options=[l for l, _ in self.choices], index=None, layout=_lay(width="100%"))
        if value is not None and self._find(value) is None and allow_custom_value:
            self.choices.append((str(value), value))
        self._sync_widget()
        self.w.observe(self._on_w, names="index")
        self._mount([self.w])

class Radio(_Choice):
    def __init__(self, choices=None, value=None, label=None, **kw):
        super().__init__(label=label, **kw)
        self._init_choice(choices, value if value is not None else (_norm_choices(choices)[0][1] if choices else None))
        self.w = W.RadioButtons(options=[l for l, _ in self.choices], index=None, layout=_lay(width="100%"))
        self._sync_widget()
        self.w.observe(self._on_w, names="index")
        self._mount([self.w])

class CheckboxGroup(Component):
    def __init__(self, choices=None, value=None, label=None, **kw):
        super().__init__(label=label, value=list(value or []), **kw)
        self.choices = _norm_choices(choices)
        self.vb = W.VBox([], layout=_lay(width="100%"))
        self._rebuild()
        self._mount([self.vb])
    def _rebuild(self):
        self._cbs = []
        for lbl, val in self.choices:
            cb = W.Checkbox(value=val in self._value, description=lbl, indent=False, layout=_lay(width="auto"))
            cb.observe(self._on_w, names="value"); self._cbs.append(cb)
        self.vb.children = tuple(self._cbs)
    def _on_w(self, ch):
        if self._muted: return
        nv = [v for (_, v), cb in zip(self.choices, self._cbs) if cb.value]
        if nv == self._value: return
        self._value = nv; self._emit("input"); self._emit("change")
    def _push(self, v):
        v = list(v or []); self._value = v
        self._muted = True
        try:
            for (_, val), cb in zip(self.choices, self._cbs): cb.value = val in v
        finally: self._muted = False
    def _update_extra(self, **kw):
        if "choices" in kw:
            self.choices = _norm_choices(kw["choices"])
            self._value = [x for x in self._value if any(x == v for _, v in self.choices)]
            self._muted = True
            try: self._rebuild()
            finally: self._muted = False
    def get(self): return list(self._value)


class Button(Component):
    _label_inside = True
    def __init__(self, value="Button", variant="secondary", size="lg", visible=True, interactive=True, **kw):
        super().__init__(label=None, value=value, visible=visible, **kw)
        style = {"primary": "primary", "stop": "danger"}.get(variant, "")
        self.w = W.Button(description=str(value), button_style=style,
                          layout=_lay(width="100%", height="28px" if size == "sm" else "36px"))
        self.w.add_class("gt-" + variant)
        self.w.disabled = interactive is False
        self.w.on_click(lambda _b: self._emit("click"))
        self._mount([self.w])
    def _push(self, v): self.w.description = str(v)
    def _set_interactive(self): self.w.disabled = self.interactive is False


class File(Component):
    def __init__(self, label=None, value=None, file_types=None, file_count="single", type="filepath",
                 interactive=None, **kw):
        super().__init__(label=label, value=None, interactive=interactive, **kw)
        self.multiple = file_count == "multiple"
        self.file_types = file_types
        self.info_w = W.HTML("")
        self.dl = W.VBox([], layout=_lay(width="100%"))
        self.up = W.FileUpload(accept=_accept(file_types), multiple=self.multiple,
                               description="📎 Elegir archivo" + ("s" if self.multiple else ""),
                               layout=_lay(width="100%"))
        self.up.observe(self._on_upload, names="value")
        self.path_t = W.Text(placeholder="…o ruta en el servidor (archivos grandes)", layout=_lay(flex="1 1 auto"))
        self.path_b = W.Button(description="Usar ruta", layout=_lay(width="110px"))
        self.path_b.on_click(lambda _b: self._use_path())
        self.path_t.on_submit(lambda _t: self._use_path()) if hasattr(self.path_t, "on_submit") else None
        self.in_box = W.VBox([self.up, W.HBox([self.path_t, self.path_b])], layout=_lay(width="100%"))
        self._mode_in = interactive is not False
        self._mount([self.in_box, self.info_w, self.dl])
        self._show_mode(self._mode_in)
        if value: self.set(value)

    def _show_mode(self, inp):
        self._mode_in = inp
        self.in_box.layout.display = "flex" if inp else "none"
    def _finalize(self):
        if self.interactive is None and not self._is_input and not self._handlers: self._show_mode(False)
    def _set_interactive(self): self._show_mode(self.interactive is not False)

    def _on_upload(self, ch):
        items = _uploader_items(self.up.value)
        if not items: return
        paths = [_fp(_save_upload_item(n, c)) for n, c in items]
        try: self.up.value = ()
        except Exception:
            try: self.up.value.clear()
            except Exception: pass
        self.set(paths if self.multiple else paths[0], user=True)
        self._emit("upload")
    def _use_path(self):
        raw = self.path_t.value.strip()
        if not raw: return
        ps = [p.strip().strip('"\'') for p in re.split(r"[\n;]", raw) if p.strip()]
        bad = [p for p in ps if not os.path.isfile(p)]
        if bad:
            if self._blocks: self._blocks._toast(f"No existe en el servidor: {bad[0]}", "error")
            return
        ps = [_fp(p) for p in ps]
        self.set(ps if self.multiple else ps[0], user=True)
        self._emit("upload")

    def get(self):
        v = self._value
        if v is None: return [] if self.multiple and False else None
        return v
    def _paths(self, v):
        if v is None or v == []: return []
        if isinstance(v, (list, tuple)): return [str(getattr(x, "name", x)) for x in v]
        return [str(getattr(v, "name", v))]
    def _push(self, v):
        if isinstance(v, str) and not isinstance(v, _FPath): v = _fp(v)
        if isinstance(v, (list, tuple)): v = [_fp(x) if isinstance(x, str) else x for x in v]
        self._value = v
        ps = self._paths(v)
        rows = []
        for p in ps:
            try: sz = _fmt_size(os.path.getsize(p))
            except OSError: sz = "?"
            b = W.Button(description="⬇️ Descargar", layout=_lay(width="130px"))
            b.on_click(lambda _b, p=p: self._download(p))
            rows.append(W.HBox([W.HTML(f"📄 <b>{_html.escape(os.path.basename(p))}</b> · {sz}<br>"
                                       f"<small style='opacity:.7'>{_html.escape(p)}</small>",
                                       layout=_lay(flex="1 1 auto")), b],
                               layout=_lay(align_items="center")))
        self.dl.children = tuple(rows)
    def _download(self, p):
        try:
            mb = os.path.getsize(p) / 1048576
            if mb > MAX_DOWNLOAD_MB:
                if self._blocks: self._blocks._toast(f"Archivo de {mb:.0f} MB: demasiado grande para descargar desde el navegador. "
                                                     f"Está en el servidor: {p}", "info")
                return
            with open(p, "rb") as f: b64 = base64.b64encode(f.read()).decode()
            mt = mimetypes.guess_type(p)[0] or "application/octet-stream"
            name = os.path.basename(p)
            self.info_w.value = (f"<a download='{_html.escape(name)}' href='data:{mt};base64,{b64}' "
                                 f"style='font-weight:700'>💾 Pulsa aquí para guardar {_html.escape(name)}</a>")
        except Exception as e:
            if self._blocks: self._blocks._toast(f"No se pudo preparar la descarga: {e}", "error")


class _Media(Component):
    kind = "media"
    def _upload_ui(self, accept):
        self.up = W.FileUpload(accept=accept, multiple=False, description="⬆️ Subir", layout=_lay(width="140px"))
        self.up.observe(self._on_upload, names="value")
        self.clr = W.Button(description="✖", layout=_lay(width="40px"))
        self.clr.on_click(lambda _b: (self.set(None, user=True), self._emit("clear")))
        self.up_box = W.HBox([self.up, self.clr])
    def _on_upload(self, ch):
        items = _uploader_items(self.up.value)
        if not items: return
        n, c = items[0]
        p = _fp(_save_upload_item(n, c))
        try: self.up.value = ()
        except Exception: pass
        self.set(p, user=True); self._emit("upload")
    def _finalize(self):
        show = self.interactive is True or (self.interactive is None and (self._is_input or self._handlers))
        self.up_box.layout.display = "flex" if show else "none"
    def _set_interactive(self): self._finalize()

class Image(_Media):
    def __init__(self, label=None, value=None, height=None, type="numpy", sources=None, **kw):
        super().__init__(label=label, value=None, **kw)
        self.height = height
        self.w = W.Image(value=b"", format="png", layout=_lay(max_height=_px(height or 300), width="auto",
                                                                   object_fit="contain"))
        self.w.layout.display = "none"
        self._upload_ui("image/*")
        self._mount([self.w, self.up_box])
        if value is not None: self.set(value)
    def _push(self, v):
        if v is None or v == "":
            self._value = None; self.w.value = b""; self.w.layout.display = "none"; return
        if not isinstance(v, str):                     # PIL / numpy → archivo
            os.makedirs(CACHE_DIR, exist_ok=True)
            p = os.path.join(CACHE_DIR, uuid.uuid4().hex[:10] + ".png")
            try:
                from PIL import Image as _PI
                (v if hasattr(v, "save") else _PI.fromarray(__import__("numpy").asarray(v))).save(p)
                v = p
            except Exception: pass
        self._value = _fp(v) if isinstance(v, str) else v
        try:
            self.w.value = _img_bytes(v); self.w.format = "png"; self.w.layout.display = "flex"
        except Exception:
            self.w.value = b""; self.w.layout.display = "none"

class Audio(_Media):
    def __init__(self, label=None, value=None, type="filepath", **kw):
        super().__init__(label=label, value=None, **kw)
        self.w = W.Audio(value=b"", format="wav", autoplay=False, controls=True, layout=_lay(width="100%"))
        self.w.layout.display = "none"
        self.msg = W.HTML("")
        self._upload_ui("audio/*")
        self._mount([self.w, self.msg, self.up_box])
        if value: self.set(value)
    def _push(self, v):
        if not v: self._value = None; self.w.value = b""; self.w.layout.display = "none"; self.msg.value = ""; return
        self._value = _fp(str(v))
        try:
            with open(str(v), "rb") as f: data = f.read()
            self.w.format = (os.path.splitext(str(v))[1].lstrip(".").lower() or "wav")
            self.w.value = data; self.w.layout.display = "flex"; self.msg.value = ""
        except Exception as e:
            self.w.layout.display = "none"; self.msg.value = f"<small>No se pudo cargar el audio: {_html.escape(str(e))}</small>"

class Video(_Media):
    def __init__(self, label=None, value=None, height=None, **kw):
        super().__init__(label=label, value=None, **kw)
        self.w = W.Video(value=b"", format="mp4", controls=True, autoplay=False, loop=False,
                         layout=_lay(height=_px(height) if height else "auto", max_width="100%", width="auto"))
        self.w.layout.display = "none"
        self.msg = W.HTML("")
        self._upload_ui("video/*")
        self._mount([self.w, self.msg, self.up_box])
        self._gen = 0
        if value: self.set(value)
    def _push(self, v):
        self._gen += 1; gen = self._gen
        if not v: self._value = None; self.w.value = b""; self.w.layout.display = "none"; self.msg.value = ""; return
        v = str(getattr(v, "name", v)); self._value = _fp(v)
        try: mb = os.path.getsize(v) / 1048576
        except OSError:
            self.w.layout.display = "none"; self.msg.value = f"<small>No existe: {_html.escape(v)}</small>"; return
        if mb <= MAX_INLINE_MB: self._show(v, gen, "")
        else:
            self.w.layout.display = "none"
            self.msg.value = f"<small>⏳ Preparando vista previa ligera ({mb:.0f} MB)… original: {_html.escape(v)}</small>"
            threading.Thread(target=self._prep, args=(v, gen, mb), daemon=True).start()
    def _prep(self, v, gen, mb):
        try:
            sm = _small_video(v)
            if gen == self._gen and sm: self._show(sm, gen, f"Vista previa ligera de {mb:.0f} MB · original: {v}")
            elif gen == self._gen: self.msg.value = f"<small>No se pudo generar vista previa. Archivo: {_html.escape(v)}</small>"
        except Exception as e:
            if gen == self._gen: self.msg.value = f"<small>Error de vista previa: {_html.escape(str(e))}</small>"
    def _show(self, path, gen, note):
        with open(path, "rb") as f: data = f.read()
        if gen != self._gen: return
        ext = os.path.splitext(path)[1].lstrip(".").lower() or "mp4"
        self.w.format = "mp4" if ext in ("m4v", "mkv") else ext
        self.w.value = data; self.w.layout.display = "flex"
        self.msg.value = f"<small>{_html.escape(note)}</small>" if note else ""


class Gallery(Component):
    def __init__(self, label=None, value=None, columns=4, height=None, allow_preview=True, **kw):
        super().__init__(label=label, value=[], **kw)
        self.columns = columns if isinstance(columns, int) else 4
        self.height, self.allow_preview = height, allow_preview
        self.items, self.sel = [], None
        self.grid = W.GridBox([], layout=_lay(
            grid_template_columns=f"repeat({self.columns}, minmax(0,1fr))", grid_gap="6px", width="100%",
            max_height=_px((height or 300) + 60), overflow_y="auto"))
        self.prev_img = W.Image(value=b"", format="jpeg", layout=_lay(max_height="520px", width="auto", object_fit="contain"))
        self.prev_vid = W.Video(value=b"", format="mp4", controls=True, layout=_lay(max_height="520px", width="auto"))
        self.prev_cap = W.HTML("")
        self.prev = W.VBox([self.prev_cap, self.prev_img, self.prev_vid], layout=_lay(display="none"))
        self._mount([self.grid, self.prev])
        if value: self.set(value)
    @staticmethod
    def _norm(v):
        out = []
        for it in (v or []):
            cap = None
            if isinstance(it, (tuple, list)) and len(it) == 2 and not isinstance(it[0], (int, float)): it, cap = it
            if isinstance(it, dict): it = it.get("name") or it.get("path") or it.get("image", {}).get("path")
            if hasattr(it, "name") and not isinstance(it, str) and not hasattr(it, "save"): it = it.name
            out.append((it, cap))
        return out
    def _thumb(self, it):
        try:
            if isinstance(it, str) and os.path.splitext(it)[1].lower() in _VIDEO_EXT:
                t = _ffmpeg_thumb(it)
                return _img_bytes(t, 360, "JPEG") if t else None
            return _img_bytes(it, 360, "JPEG")
        except Exception: return None
    def _push(self, v):
        self.items = self._norm(v); self.sel = None; self._value = [(a, b) for a, b in self.items]
        self.prev.layout.display = "none"
        cells = []
        h = _px(max(60, (self.height or 200) - 40))
        for i, (it, cap) in enumerate(self.items):
            tb = self._thumb(it); _pace()
            img = W.Image(value=tb or b"", format="jpeg", layout=_lay(max_height=h, width="auto", object_fit="contain"))
            nm = cap if cap else (os.path.basename(it) if isinstance(it, str) else f"#{i + 1}")
            b = W.Button(description=str(nm)[:40], tooltip="Seleccionar / ampliar", layout=_lay(width="100%"))
            b.on_click(lambda _b, i=i: self._click(i))
            cell = W.VBox([img, b], layout=_lay(align_items="center", border="2px solid transparent", padding="2px"))
            cell.add_class("gt-gcell"); cells.append(cell)
        self.grid.children = tuple(cells)
    def _click(self, i):
        self.sel = i
        for j, c in enumerate(self.grid.children): c.layout.border = "2px solid #6a11cb" if j == i else "2px solid transparent"
        it, cap = self.items[i]
        if self.allow_preview:
            try:
                if isinstance(it, str) and os.path.splitext(it)[1].lower() in _VIDEO_EXT:
                    sz = os.path.getsize(it) / 1048576
                    p = it if sz <= MAX_INLINE_MB else (_small_video(it) or it)
                    with open(p, "rb") as f: self.prev_vid.value = f.read()
                    self.prev_vid.layout.display = "flex"; self.prev_img.layout.display = "none"
                else:
                    self.prev_img.value = _img_bytes(it, 1400, "JPEG"); self.prev_img.layout.display = "flex"
                    self.prev_vid.layout.display = "none"
                self.prev_cap.value = f"<b>{_html.escape(str(cap or ''))}</b>"
                self.prev.layout.display = "flex"
            except Exception: pass
        self._emit("select", SelectData(i, {"image": {"path": it}, "caption": cap} if cap else it))
    def get(self): return list(self._value or [])
    def set(self, v, user=False):
        old = [(a, b) for a, b in self._norm(v)] if v else []
        prev = self._value
        self._push(v)
        if prev != self._value: self._emit("change")


class Timer(Component):
    def __init__(self, value=1.0, active=True, **_):
        self._blocks = _cur_blocks(); self.interval = float(value); self.active = active
        self._handlers = {}; self._is_input = False; self._muted = False; self._value = None
        self._busy = threading.Lock(); self._th = None
        if self._blocks is not None: self._blocks._timers.append(self)
    def tick(self, fn=None, inputs=None, outputs=None, **kw): return self._on("tick", fn, inputs, outputs, **kw)
    def _start(self):
        if self._th and self._th.is_alive(): return
        self._stop = False
        self._th = threading.Thread(target=self._loop, daemon=True); self._th.start()
    def _loop(self):
        while not self._stop:
            time.sleep(self.interval)
            if not self.active or not self._handlers.get("tick"): continue
            if self._busy.acquire(blocking=False):
                try:
                    for ev in list(self._handlers["tick"]): ev._quiet = True; ev.fire(wait=True)
                finally: self._busy.release()
    def _update(self, **kw):
        if "value" in kw: self.interval = float(kw["value"])
        if "active" in kw: self.active = bool(kw["active"])

# ─────────────────────────────── render dinámico ───────────────────────────────
class _Renderable:
    def __init__(self, fn, inputs, blocks, parent):
        self.fn, self.blocks = fn, blocks
        self.inputs = [inputs] if isinstance(inputs, Component) else list(inputs or [])
        self.container = W.VBox(layout=_lay(width="100%", gap="6px"))
        self._lock = threading.Lock()
        if parent is not None: parent._add(self.container, None)
        for c in self.inputs: c._on("change", self.refresh_async)
        if blocks is not None: blocks._renders.append(self)
    def refresh_async(self, *_):
        threading.Thread(target=self.refresh, daemon=True).start()
    def refresh(self):
        with self._lock:
            ctx = _RenderCtx(self.blocks)
            s = _stack(); s.append(ctx)
            try:
                self.fn(*[c.get() for c in self.inputs])
            except Exception as e:
                traceback.print_exc()
                if self.blocks: self.blocks._toast(f"Error al dibujar sección: {e}", "error")
            finally:
                if ctx in s: s.remove(ctx)
            if self.blocks: self.blocks._finalize()
            self.container.children = tuple(ctx._kids)

def render(inputs=None, triggers=None, **_):
    def deco(fn):
        _Renderable(fn, inputs, _cur_blocks(), _parent())
        return fn
    return deco

# ─────────────────────────────── Blocks ───────────────────────────────
_SUPPRESS = [False]   # el runner lo activa para montar la UI sin mostrarla todavía

class Blocks(_Layout):
    def __init__(self, title=None, css=None, theme=None, **_):
        self._blocks = self; self.blocks = self
        self.scale = self.min_width = None
        self.title, self.css = title, css
        self._pending, self._renders, self._timers, self._loads = [], [], [], []
        self._layouts, self._kids, self._tabs = [self], [], []
        self._parent_blocks, self._launched, self._rendered_into = None, False, False
        self._toasts = []
        self._style = W.HTML(f"<style>{_CSS_BASE}\n{css or ''}</style>")
        self._status = W.VBox([], layout=_lay(width="100%"))
        self._jobs = W.VBox([], layout=_lay(width="100%"))
        self.inner = W.VBox(layout=_lay(width="100%", gap="6px"))
        self.outer = W.VBox([self._style, self._status, self._jobs, self.inner],
                            layout=_lay(width="100%", max_width="1120px"))
        self.outer.add_class("gt-app")
        self.root = self.outer
        _LAST_BLOCKS[0] = self

    # --- barra de estado
    def _top(self): return self._parent_blocks._top() if self._parent_blocks else self
    def _toast(self, msg, kind="info"):
        t = self._top()
        col = {"error": ("#b71c1c", "#ffebee", "❌"), "info": ("#0d47a1", "#e3f2fd", "ℹ️")}.get(kind, ("#333", "#eee", ""))
        w = W.HTML(f"<div style='border-left:5px solid {col[0]};background:{col[1]};color:#111;padding:8px 12px;"
                   f"border-radius:6px;white-space:pre-wrap'>{col[2]} {_html.escape(str(msg))}</div>")
        t._status.children = tuple(t._status.children)[-2:] + (w,)
        def _rm():
            try: t._status.children = tuple(c for c in t._status.children if c is not w)
            except Exception: pass
        tm = threading.Timer(20 if kind == "error" else 8, _rm); tm.daemon = True; tm.start()
    def _job_add(self, row): t = self._top(); t._jobs.children = tuple(t._jobs.children) + (row,)
    def _job_del(self, row):
        t = self._top(); t._jobs.children = tuple(c for c in t._jobs.children if c is not row)

    # --- eventos de carga
    def load(self, fn=None, inputs=None, outputs=None, **kw):
        ev = Event(fn, inputs, outputs, self, **kw); self._loads.append(ev); return ev
    def queue(self, *a, **k): return self
    def _finalize(self):
        for l in list(self._layouts): l._flush()
        pend, self._pending = self._pending, []
        for c in pend:
            try: c._finalize()
            except Exception: pass
    def _start(self):
        if self._launched: return
        self._launched = True
        self._finalize()
        def go():
            for r in list(self._renders):
                try: r.refresh()
                except Exception: traceback.print_exc()
            for ev in list(self._loads): ev.fire()
            for t in self._timers: t._start()
        threading.Thread(target=go, daemon=True).start()
    def launch(self, **kw):
        self._finalize()
        if _SUPPRESS[0]: return (self, None, None)
        _display(self.outer); self._start()
        return (self, None, None)
    def render(self):
        """Monta este Blocks dentro del contenedor actual (p. ej. como pestaña)."""
        p = _parent()
        pb = _cur_blocks()
        if pb is not None and pb is not self: self._parent_blocks = pb
        self._style.value = ""   # el CSS lo aporta el Blocks principal
        self.outer.layout.max_width = "100%"
        if p is not None: p._add(self.outer, self)
        if pb is not None and pb is not self:
            pb._children_blocks = getattr(pb, "_children_blocks", []) + [self]
        return self
    def start_all(self):
        self._start()
        for b in getattr(self, "_children_blocks", []): b._start()
    def close(self):
        for t in self._timers: t._stop = True

def close_all(): pass

class themes:
    @staticmethod
    def Soft(*a, **k): return None


_CSS_BASE = """
.gt-app { margin: 0 auto; }
.gt-app .gt-label { font-size: .9em; }
.gt-app .gt-info { opacity: .75; }
.gt-app .gt-primary.widget-button, .gt-app button.gt-primary {
  background: linear-gradient(135deg,#667eea 0%,#764ba2 100%) !important; color: #fff !important;
  font-weight: 600 !important; border-radius: 12px !important; }
.gt-app .gt-secondary.widget-button, .gt-app button.gt-secondary { border-radius: 10px !important; }
.gt-app .gt-code textarea, .gt-app textarea.gt-code, .gt-app .gt-code pre { font-family: monospace !important; }
.gt-app .gt-ro-box { border: 1px solid rgba(128,128,128,.35); border-radius: 6px; padding: 6px 8px; }
.gt-app .gt-md table { border-collapse: collapse; } .gt-app .gt-md td, .gt-app .gt-md th { border: 1px solid #8884; padding: 3px 8px; }
.gt-app .gt-group { border: 1px solid rgba(128,128,128,.3); border-radius: 8px; padding: 6px; }
"""
