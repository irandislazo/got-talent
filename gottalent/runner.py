import sys, time, traceback, __main__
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
    """Ejecuta setup + UI y muestra la interfaz nativa del notebook.
    skip=[...] celdas a saltar · only=[...] solo esas · desde=N empieza en la celda N."""
    seq = list(only) if only else [n for n in S.SETUP if n not in skip]
    if desde is not None and desde in seq: seq = seq[seq.index(desde):]
    for i, n in enumerate(seq, 1):
        _run_stage(n, i, len(seq))
    if ui: return launch_ui(extras=extras)

def launch_ui(extras=True):
    """Construye la UI principal (celda 27) y las mini-apps como pestañas extra.
    Todo se muestra DENTRO del notebook: sin servidor ni enlaces externos."""
    from IPython.display import display as _display
    _exec(S.UI)                       # define demo + _main_tabs (+ display inline)
    if extras:
        for n, var, _t in S.EXTRA_TABS:
            try:
                _exec(n)              # cada mini-app se monta sola en _main_tabs
            except BaseException:
                print(f"⚠ Pestaña extra omitida ({_file(n).stem}):\n{traceback.format_exc()}")
    if not NS.get("_UI_DISPLAYED"):
        _display(NS["demo"])          # runner: mostrar la UI bajo la celda actual
        NS["_UI_DISPLAYED"] = True
    print(f"\n{'█'*60}\n🎬 UI LISTA (interfaz nativa del notebook — sin enlaces externos)\n{'█'*60}")
    return NS["demo"]

def tool(nombre):
    """Ejecuta una celda suelta; su UI (si tiene) se muestra inline."""
    n = S.TOOLS.get(nombre)
    if n is None: raise KeyError(f"Herramientas: {', '.join(S.TOOLS)}")
    _exec(n)
