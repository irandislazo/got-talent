import sys, time, traceback, threading, __main__
from pathlib import Path
from . import stages as S

CODE = Path(__file__).parent / "stages_code"
NS = __main__.__dict__          # mismo espacio global que un kernel Jupyter

def _file(n):
    return next(CODE.glob(f"c{n:02d}_*.py"))

def _exec(n):
    p = _file(n)
    exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), NS)

def _run_stage(n, i, total):
    t = time.time()
    print(f"\n{'═'*60}\n▶ [{i}/{total}] {_file(n).stem}\n{'═'*60}", flush=True)
    try:
        _exec(n)
    except BaseException:
        print(f"\n❌ Falló la etapa {_file(n).stem}:\n{traceback.format_exc()}")
        raise
    print(f"✓ {_file(n).stem} ({time.time()-t:.0f}s)", flush=True)

def run(skip=(), only=None, desde=None, ui=True, extras=True):
    """Ejecuta setup + UI nativa (ipywidgets) bajo la celda.
    skip=[...] celdas a saltar · only=[...] solo esas · desde=N empieza en la celda N."""
    seq = list(only) if only else [n for n in S.SETUP if n not in skip]
    if desde is not None and desde in seq: seq = seq[seq.index(desde):]
    for i, n in enumerate(seq, 1):
        _run_stage(n, i, len(seq))
    if ui: return launch_ui(extras=extras)

def launch_ui(extras=True):
    try:
        import ipywidgets
        from . import nui
    except BaseException:
        print("❌ ipywidgets no disponible en el kernel:\n" + traceback.format_exc()); raise
    print(f"▶ Construyendo UI (ipywidgets {ipywidgets.__version__})…", flush=True)
    NS["nui"] = nui
    nui._SUPPRESS[0] = True                      # construir sin mostrar todavía
    _done = threading.Event(); _t0 = time.time(); _mt = threading.main_thread().ident
    def _wd():
        while not _done.wait(30):
            fr = sys._current_frames().get(_mt)
            print(f"⏳ Construyendo UI desde hace {time.time()-_t0:.0f}s; ahora en:\n" +
                  "".join(traceback.format_stack(fr)[-6:]) if fr else "", flush=True)
    threading.Thread(target=_wd, daemon=True).start()
    try:
        try: _exec(S.UI)
        except BaseException:
            print(f"❌ Falló la construcción de la UI:\n{traceback.format_exc()}"); raise
        if extras:
            for n, var, _t in S.EXTRA_TABS:
                try: _exec(n)
                except BaseException: print(f"⚠ Pestaña extra omitida ({_file(n).stem}):\n{traceback.format_exc()}")
        demo = NS["demo"]
        if extras:
            with demo:
                with NS["_main_tabs"]:
                    for n, var, title in S.EXTRA_TABS:
                        b = NS.get(var)
                        if b is None: continue
                        try:
                            with nui.Tab(title): b.render()
                        except BaseException:
                            print(f"⚠ No se pudo montar «{title}»:\n{traceback.format_exc()}")
    finally:
        nui._SUPPRESS[0] = False
        _done.set()
    print(f"✓ UI construida en {time.time()-_t0:.1f}s", flush=True)
    try:
        demo.launch()
        demo.start_all()
    except BaseException:
        print(f"❌ Falló al mostrar la UI:\n{traceback.format_exc()}"); raise
    print("🎬 UI LISTA ↓ (debajo de esta celda)", flush=True)
    NS["demo"] = demo
    return None

def tool(nombre):
    """Ejecuta una celda suelta; si es una mini-UI, se muestra bajo la celda."""
    n = S.TOOLS.get(nombre)
    if n is None: raise KeyError(f"Herramientas: {', '.join(S.TOOLS)}")
    from . import nui
    NS["nui"] = nui
    _exec(n)
