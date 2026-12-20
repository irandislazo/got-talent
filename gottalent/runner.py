import os, sys, time, traceback, __main__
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

def run(skip=(), only=None, desde=None, ui=True, extras=True, share=True):
    """Ejecuta setup + UI y la abre SOLO como enlace (sin iframe bajo la celda).
    skip=[...] celdas a saltar · only=[...] solo esas · desde=N empieza en la celda N."""
    if os.environ.get("GT_SKIP_BOOTSTRAP") != "1":
        # Comprueba/instala lo que falte (soundfile, gradio, Wan2GP...) con el Python del kernel. Idempotente.
        from . import bootstrap
        bootstrap.ensure_all()
    seq = list(only) if only else [n for n in S.SETUP if n not in skip]
    if desde is not None and desde in seq: seq = seq[seq.index(desde):]
    for i, n in enumerate(seq, 1):
        _run_stage(n, i, len(seq))
    if ui: return launch_ui(extras=extras, share=share)

def launch_ui(extras=True, share=True):
    import warnings   # aviso informativo de Gradio 6 (css/theme se siguen aplicando); se silencia
    warnings.filterwarnings("ignore", message="The parameters have been moved from the Blocks constructor")
    import gradio as gr
    try: gr.close_all()      # si se relanza la UI en la misma sesión, libera el puerto 7860
    except Exception: pass
    paths, orig = [], gr.Blocks.launch
    def _fake(self, *a, **k):                    # captura allowed_paths, no lanza nada
        paths.extend(k.get("allowed_paths") or []); return (self, None, None)
    gr.Blocks.launch = _fake
    try:
        _exec(S.UI)
        if extras:
            for n, var, _t in S.EXTRA_TABS:
                try: _exec(n)
                except BaseException: print(f"⚠ Pestaña extra omitida ({_file(n).stem}):\n{traceback.format_exc()}")
    finally:
        gr.Blocks.launch = orig
    demo = NS["demo"]
    if extras:
        with demo:
            with NS["_main_tabs"]:
                for n, var, title in S.EXTRA_TABS:
                    b = NS.get(var)
                    if b is None: continue
                    try:
                        with gr.Tab(title): b.render()
                    except BaseException:
                        print(f"⚠ No se pudo montar «{title}»:\n{traceback.format_exc()}")
    if share:
        from . import tunnel
        tunnel.ensure_frpc()        # descarga/verifica frpc para que gradio.live funcione (reintentos)
    kw = dict(share=share, show_error=True, inline=False, prevent_thread_lock=True)
    if os.environ.get("VAST_TCP_PORT_7860"): kw["server_name"] = "0.0.0.0"   # puerto expuesto en vast.ai
    if paths: kw["allowed_paths"] = list(dict.fromkeys(paths))
    _, local, public = demo.queue(max_size=10).launch(**kw)
    cf = pg = None
    direct = None
    if share:
        from . import tunnel
        direct = tunnel.vast_direct_url()
        port = tunnel.port_of(local)
        print("→ Creando enlace Cloudflare ...")
        cf = tunnel.cloudflare_url(port)
        if not cf:
            print("→ Cloudflare no disponible; probando túnel pinggy (SSH 443, sin descargas) ...")
            pg = tunnel.pinggy_url(port)
        if not public:
            print("⚠ No se obtuvo el enlace gradio.live (frpc no disponible en esta instancia).")
    url = public or cf or pg or local
    print(f"\n{'█'*60}\n🎬 UI LISTA → abre cualquiera de estos enlaces en una pestaña nueva:")
    if public: print(f"   🔗 Gradio:     {public}")
    if cf:     print(f"   ☁️  Cloudflare: {cf}")
    if pg:     print(f"   🌐 Pinggy:     {pg}   (dura 60 min; si pide aviso, acepta)")
    if direct: print(f"   🖥  vast.ai directo: {direct}")
    if not (public or cf or pg or direct): print(f"   (solo local) {local}")
    print('█'*60)
    NS["UI_CLOUDFLARE_URL"], NS["UI_GRADIO_URL"] = cf, public
    NS["UI_URL"] = url
    return url

def tool(nombre):
    """Ejecuta una celda suelta. Si abre una UI Gradio, solo muestra el enlace (sin iframe)."""
    n = S.TOOLS.get(nombre)
    if n is None: raise KeyError(f"Herramientas: {', '.join(S.TOOLS)}")
    orig = None
    try:
        import gradio as gr
        orig = gr.Blocks.launch
        def _l(self, *a, **k):
            k["inline"] = False
            return orig(self, *a, **k)
        gr.Blocks.launch = _l
    except Exception:
        pass
    try:
        _exec(n)
    finally:
        if orig is not None: gr.Blocks.launch = orig
