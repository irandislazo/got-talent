# ═══════════════════════════════════════════════════════════════
# CELDA 14c (NUEVA): LTX-2.5 (motor de los notebooks AIQUEST) como 2ª opción seleccionable
#   - NO toca LTX-2.3 ni el flujo: por defecto LTX_ENGINE = "2.5"; LTX-2.3 sigue disponible y seleccionable.
#   - LTX-2.5 corre en su PROPIO Wan2GP (commit fijado) y su PROPIO venv → /tmp/ltx25nb. Nada compartido.
#   - Usa, sin cambios, las funciones generate_video (imagen→video) y generate_avatar (lipsync) de los notebooks
#     "ltx-2-5-22b-distilled-video-generator" y "…lip-sync-avatar-audio" (carga INT8 + tensor-parallel 2×T4).
#   - El modelo se carga UNA vez por tanda de clips y se libera solo tras LTX25_IDLE_S s sin trabajo (VRAM libre p/ Qwen).
#   - Misma interfaz que el resto: get_ltx_backend().generate(...) → las Celdas 14/15/16/17 y los wrappers no cambian.
# ═══════════════════════════════════════════════════════════════
import os, sys, re, json, time, shutil, random, subprocess, threading, queue, collections, atexit
import psutil
import gottalent as _gt_pkg

LTX_ENGINE = globals().get("LTX_ENGINE", "2.5")            # "2.5" (defecto) | "2.3"
LTX_ENGINE_LABELS = {"2.3": "LTX 2.3 — Q4 GGUF (actual)",
                     "2.5": "LTX 2.5 — 22B INT8 (notebooks: imagen→video + lipsync)"}
LTX25_IDLE_S = float(os.environ.get("LTX25_IDLE_S", "240"))

def _pick_base(name):
    """Dónde viven venv/repo/temporales: /kaggle/tmp (disco grande) si es apto; si no, /tmp. Evita 'Read-only file system'
    al llenar /tmp con los varios GB de torch de cada venv."""
    big, opts, mnt = "/kaggle/tmp", "", ""
    try:
        if os.path.isdir(big) and os.access(big, os.W_OK) and shutil.disk_usage(big).free > 40 * 1024**3:
            for l in open("/proc/mounts"):
                f = l.split()
                if len(f) > 3 and (big + "/").startswith(f[1].rstrip("/") + "/") and len(f[1]) >= len(mnt):
                    mnt, opts = f[1], f[3]
            if "noexec" not in opts.split(","):
                return f"{big}/{name}"
    except Exception:
        pass
    return f"/tmp/{name}"

def _pip_env(base):
    """pip y los motores usan temporales y caché en el disco grande (la caché se comparte: torch se baja una sola vez)."""
    e = os.environ.copy()
    t, c = f"{base}/tmp", os.path.join(os.path.dirname(base), "pipcache")
    os.makedirs(t, exist_ok=True); os.makedirs(c, exist_ok=True)
    e.update(TMPDIR=t, PIP_CACHE_DIR=c)
    return e

LTX25NB_BASE    = _pick_base("ltx25nb")
LTX25NB_REPO    = f"{LTX25NB_BASE}/Wan2GP"
LTX25NB_VENV    = f"{LTX25NB_BASE}/venv"
LTX25NB_PY      = f"{LTX25NB_VENV}/bin/python"
LTX25NB_SCRIPT  = f"{LTX25NB_BASE}/run_ltx25nb_worker.py"
LTX25NB_OUT     = f"{LTX25NB_BASE}/outputs"
LTX25NB_COMMIT  = "f02a38275fa43057ea75814e8ef4368e5530dcf2"   # el mismo que fijan los notebooks
LTX25NB_MODELS  = "/kaggle/tmp/ltx25_models" if os.path.isdir("/kaggle") else "/tmp/ltx25_models"
LTX25NB_LEGACY  = "/tmp/models"                                 # descargas previas (Celda 12): se reutilizan
_LTX25NB_READY  = {"ok": False}

_GEMMA = "gemma4-12b-ltx-v1"
_REPO_HF = "DeepBeepMeep/LTX-2"
_BIG = [("ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors", 19.48),
        (f"{_GEMMA}/{_GEMMA}_int8_convrot.safetensors", 12.92),
        ("ltx-2.5-22b_text_embedding_projection_bf16.safetensors", 2.31),
        ("ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors", 1.62),
        ("ltx-2.5-22b_video_vae_bf16.safetensors", 1.45),
        ("ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors", 1.00),
        ("ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors", 0.41),
        ("ltx-2.5-22b_vocoder_bf16.safetensors", 0.26),
        ("ltx-2.5-22b_audio_vae_bf16.safetensors", 0.11)]
_SMALL = [f"{_GEMMA}/{n}" for n in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]
_PIP = ["comfy-kitchen==0.2.35", "optimum-quanto==0.2.7", "transformers==4.54.0", "diffusers==0.36.0",
        "accelerate>=1.1.1", "einops", "soundfile", "scipy",
        "huggingface_hub[hf_xet]<1.0", "hf_xet>=1.5.2"]          # = Paso 1 de los notebooks

# ── Resoluciones: se añaden 768p y 1080p a los selectores (las demás opciones y su lógica quedan igual) ──
for _r in ("768p", "1080p"):
    if _r not in LTX_RES_CHOICES:
        LTX_RES_CHOICES.append(_r)

def ltx_resolve(kind, image_path, default=None):
    """Igual que la de la Celda 14b, con 768p (→768) y 1080p (→1088) además de 720p/540p/480p."""
    res, asp = LTX_UI_CFG.get(kind + "_res"), LTX_UI_CFG.get(kind + "_aspect")
    if not res or res == LTX_RES_DEFAULT:
        return default
    base = {"1080p": 1088, "768p": 768, "720p": 704, "540p": 544, "480p": 480}.get(res, 704)
    ratios = {"16:9 Landscape": 16/9, "4:3 Standard": 4/3, "1:1 Square": 1.0, "3:4 Portrait": 3/4, "9:16 Portrait": 9/16}
    ratio = None
    if asp == LTX_AUTO_ASPECT and image_path and os.path.exists(image_path):
        try:
            from PIL import Image
            with Image.open(image_path) as im:
                ratio = im.width / im.height
        except Exception:
            ratio = None
    if ratio is None:
        ratio = ratios.get(asp, 16/9)
    if ratio >= 1.0:
        h, w = base, int(base * ratio)
    else:
        w, h = base, int(base / ratio)
    return (w // 32) * 32, (h // 32) * 32

# ═══════════════════════════════════════════════════════════════
# Preparación aislada: Wan2GP fijado + venv + pesos + script del worker
# ═══════════════════════════════════════════════════════════════
def _l25(msg):
    log(f"[LTX-2.5] {msg}")

def _l25_run(cmd, what, timeout=1800, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"[LTX-2.5] {what} falló:\n{((r.stderr or '') + (r.stdout or ''))[-1500:]}")
    return r

def _l25_setup_repo():
    os.makedirs(LTX25NB_REPO, exist_ok=True)
    g = lambda *a: subprocess.run(["git", "-C", LTX25NB_REPO, *a], capture_output=True, text=True)
    if not os.path.isdir(os.path.join(LTX25NB_REPO, ".git")):
        g("init", "-q"); g("remote", "add", "origin", "https://github.com/DeepBeepMeep/Wan2GP.git")
    if g("rev-parse", "HEAD").stdout.strip() != LTX25NB_COMMIT:
        _l25(f"Descargando Wan2GP @ {LTX25NB_COMMIT[:10]} (carpeta aislada {LTX25NB_REPO})...")
        r = g("fetch", "-q", "--depth", "1", "origin", LTX25NB_COMMIT)
        if r.returncode != 0:
            raise RuntimeError("[LTX-2.5] git fetch falló: " + (r.stderr or "")[-500:])
        g("reset", "-q", "--hard", "FETCH_HEAD")
    else:
        g("reset", "-q", "--hard")      # deshace parches viejos; el motor los reaplica al arrancar

    # Patch 0: la interfaz web de Wan2GP (alias 'gr') no se usa aquí (pipeline
    # headless): se sustituye por un stub vacío en TODO el repo y se quita de
    # requirements.txt, para que el venv ni siquiera la instale.
    import re as _re0
    _stub0 = (
        "class _GrStubMeta(type):  # AIQ webui stub\n"
        "    def __getattr__(cls, _n):\n"
        "        return lambda *a, **k: None\n"
        "class gr(metaclass=_GrStubMeta):  # interfaz web de Wan2GP: no se usa en el pipeline\n"
        "    pass\n"
    )
    _web0 = set()
    for _root0, _dirs0, _files0 in os.walk(LTX25NB_REPO):
        if os.sep + ".git" in _root0:
            continue
        for _fn0 in _files0:
            if not _fn0.endswith(".py"):
                continue
            _p0 = os.path.join(_root0, _fn0)
            try:
                _s0 = open(_p0, encoding="utf-8").read()
            except Exception:
                continue
            def _grab0(m):
                _web0.add(m.group(1).lower())
                return _stub0
            _t0 = _re0.sub(r"(?m)^import (\w+) as gr[ \t]*$", _grab0, _s0)
            if _t0 != _s0:
                open(_p0, "w", encoding="utf-8").write(_t0)
    _rq0 = os.path.join(LTX25NB_REPO, "requirements.txt")
    if _web0 and os.path.exists(_rq0):
        _lines0 = []
        with open(_rq0, encoding="utf-8") as f:
            for _l0 in f:
                _tok0 = _re0.split(r"[\s<>=!~\[;#]", _l0.strip().split("#")[0].split(";")[0].strip(), 1)[0].lower()
                if _tok0 and any(_tok0 == _p0 or _tok0.startswith(_p0 + "-") or _tok0.startswith(_p0 + "_")
                                 for _p0 in _web0):
                    continue
                _lines0.append(_l0)
        with open(_rq0, "w", encoding="utf-8") as f:
            f.writelines(_lines0)
        print(f"  ✓ Interfaz web de Wan2GP sustituida por stub ({len(_web0)} paquete(s) fuera del venv)")

def _l25_pip(pc, args, timeout=3600):
    p = subprocess.Popen(pc + ["install", "--timeout", "120", "--retries", "5", "--no-warn-conflicts"] + args,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=_pip_env(LTX25NB_BASE))
    t0, last, tail = time.time(), 0.0, []
    for l in p.stdout:
        l = l.rstrip(); tail = (tail + [l])[-40:]
        if l.startswith(("ERROR", "Successfully")) or (l.startswith(("Collecting", "Downloading")) and time.time() - last > 10):
            _l25(f"pip: {l[:140]}"); last = time.time()
        if time.time() - t0 > timeout:
            p.kill(); raise RuntimeError("[LTX-2.5] pip: timeout\n" + "\n".join(tail))
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("[LTX-2.5] pip falló:\n" + "\n".join(tail))

_L25_TORCH = ["torch==2.11.0+cu128", "torchvision==0.26.0+cu128", "torchaudio==2.11.0+cu128"]   # stack propio y coherente (el del sistema trae torchvision descuadrado)
_L25_BASE = ["numpy", "pillow", "psutil", "safetensors", "tqdm", "pyyaml", "requests", "sentencepiece", "gguf==0.17.1",
             "ffmpeg-python", "imageio", "imageio-ffmpeg", "opencv-python-headless"]
_L25_SKIP = ("torch", "torchvision", "torchaudio", "transformers", "diffusers", "huggingface", "optimum", "gguf", "accelerate", "comfy", "kernels")
_L25_PIPNAME = {"cv2": "opencv-python-headless", "PIL": "pillow", "yaml": "pyyaml", "skimage": "scikit-image", "sklearn": "scikit-learn",
                "dateutil": "python-dateutil", "attr": "attrs", "google": "protobuf"}
_L25_CHECK = ("import sys, importlib.metadata as m, torch, torchvision, transformers, diffusers, accelerate, einops, soundfile;"
              "sys.path.insert(0, %r);"
              "from transformers import PreTrainedModel, AutoModelForCausalLM; import optimum.quanto;"
              "m.version('comfy-kitchen'); from mmgp import offload, quant_router;"
              "print(torch.__version__, torchvision.__version__, transformers.__version__, diffusers.__version__)") % LTX25NB_REPO

def _l25_missing(text):
    m = re.findall(r"No module named '([A-Za-z0-9_]+)", text or "")
    return (m[-1], _L25_PIPNAME.get(m[-1], m[-1].replace("_", "-"))) if m else (None, None)

def _l25_check_heal(pc, cfile, tries=12):
    subprocess.run(pc + ["uninstall", "-y", "kernels"], capture_output=True)      # transformers 4.54 lo importa si existe y exige hub>=1.x
    tried, err = set(), ""
    for _ in range(tries):
        r = subprocess.run([LTX25NB_PY, "-c", _L25_CHECK], capture_output=True, text=True, timeout=900, cwd=LTX25NB_REPO)
        if r.returncode == 0:
            _l25(f"venv OK → torch/torchvision/transformers/diffusers: {r.stdout.strip()}"); return True, ""
        err = ((r.stderr or "") + (r.stdout or ""))[-1800:]
        mod, pkg = _l25_missing(err)
        if not mod or mod in tried:
            return False, err
        tried.add(mod); _l25(f"falta el módulo '{mod}' → instalo {pkg}")
        try: _l25_pip(pc, ["-c", cfile, pkg])
        except Exception as e: return False, str(e)[-1800:]
    return False, err

def _l25_install_full(pc, cfile):
    with open(os.path.join(LTX25NB_REPO, "requirements.txt")) as f:
        reqs = [l.rstrip("\n") for l in f if l.strip() and not l.lstrip().startswith(("#", "-", "git+")) and not l.strip().lower().startswith(_L25_SKIP)]
    reqs = ["onnxruntime-gpu>=1.22.0" if l.startswith("onnxruntime-gpu==") and "dev" in l else l for l in reqs]
    rf = os.path.join(LTX25NB_BASE, "wan2gp_requirements.txt"); open(rf, "w").write("\n".join(reqs) + "\n")
    _l25_pip(pc, ["-c", cfile, "-r", rf])

def _l25_setup_venv():
    """venv 100% aislado (SIN system-site-packages): su propio torch/torchvision cu128, como el de LTX-2.3."""
    marker = os.path.join(LTX25NB_BASE, ".deps_ok2")
    if os.path.exists(marker) and os.path.exists(LTX25NB_PY):
        return
    shutil.rmtree(LTX25NB_VENV, ignore_errors=True)
    if LTX25NB_BASE != "/tmp/ltx25nb":
        shutil.rmtree("/tmp/ltx25nb/venv", ignore_errors=True)         # venv viejo en /tmp: libera espacio
    _l25("Creando entorno aislado (venv propio, sin paquetes del sistema)...")
    _l25_run([sys.executable, "-m", "venv", "--without-pip", LTX25NB_VENV], "crear venv")
    pc = [sys.executable, "-m", "pip", "--python", LTX25NB_PY]
    if subprocess.run(pc + ["--version"], capture_output=True).returncode != 0:
        raise RuntimeError("[LTX-2.5] pip no soporta --python (actualiza pip).")
    _l25("Instalando torch/torchvision cu128 en el venv (~4 GB, solo la primera vez)...")
    _l25_pip(pc, _L25_TORCH + ["--index-url", "https://download.pytorch.org/whl/cu128", "--extra-index-url", "https://pypi.org/simple"])
    r = subprocess.run([LTX25NB_PY, "-c", "import torch,torchvision;print(torch.__version__,torchvision.__version__)"], capture_output=True, text=True)
    if r.returncode != 0 or "cu128" not in r.stdout:
        raise RuntimeError("[LTX-2.5] torch del venv no importa o no es cu128:\n" + ((r.stderr or "") + (r.stdout or ""))[-800:])
    tv, vv = r.stdout.split()
    cfile = os.path.join(LTX25NB_BASE, "constraints.txt")
    open(cfile, "w").write(f"torch=={tv.split('+')[0]}\ntorchvision=={vv.split('+')[0]}\ntorchaudio==2.11.0\n")
    _l25(f"torch del venv: {tv} | {vv}")
    _l25("Instalando dependencias del notebook en el venv (solo la primera vez)...")
    _l25_pip(pc, ["-c", cfile] + _PIP + _L25_BASE)
    ok, err = _l25_check_heal(pc, cfile)
    if not ok:                                         # red de seguridad: requirements completos de Wan2GP (lento)
        _l25("⚠️ la instalación ligera no bastó → instalo los requirements completos de Wan2GP...")
        _l25_install_full(pc, cfile)
        _l25_pip(pc, ["-c", cfile] + _PIP)
        ok, err = _l25_check_heal(pc, cfile)
    if not ok:
        raise RuntimeError("[LTX-2.5] El venv no importa lo necesario:\n" + err)
    open(marker, "w").write("ok")

def _l25_download_models():
    from huggingface_hub import hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.join(LTX25NB_MODELS, _GEMMA), exist_ok=True)
    attached = {}
    if os.path.isdir("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            for f in files:
                attached.setdefault(f, os.path.join(root, f))
    def have(rel):
        d = os.path.join(LTX25NB_MODELS, rel)
        return os.path.exists(d) and os.path.getsize(d) > 0
    def reuse(rel):                                   # descarga previa (Celda 12) o dataset adjunto → symlink, sin copiar
        d = os.path.join(LTX25NB_MODELS, rel)
        for src in (os.path.join(LTX25NB_LEGACY, rel), attached.get(os.path.basename(rel))):
            if src and os.path.exists(src) and os.path.getsize(src) > 1024 * 1024:
                if os.path.lexists(d): os.remove(d)
                os.symlink(src, d); return True
        return False
    todo = [(rel, gb) for rel, gb in _BIG if not have(rel) and not reuse(rel)]
    need = sum(gb for _, gb in todo)
    free = shutil.disk_usage(LTX25NB_MODELS).free / 1024**3
    if need:
        _l25(f"Descargando {need:.1f} GB de pesos a {LTX25NB_MODELS} ({free:.0f} GB libres)...")
        if need > free - 2:
            raise RuntimeError(f"[LTX-2.5] Falta espacio: se necesitan {need:.0f} GB y hay {free:.0f} GB libres. "
                               f"Libera disco (pestaña 🧹 Limpieza) y reintenta.")
    done = threading.Event()
    def _used():
        t = 0
        for r, _, fs in os.walk(LTX25NB_MODELS):
            for f in fs:
                try:
                    if not os.path.islink(os.path.join(r, f)): t += os.path.getsize(os.path.join(r, f))
                except OSError:
                    pass
        return t
    def mon():
        base = _used()
        while not done.wait(30):
            _l25(f"⬇️ {(_used() - base) / 1e9:.1f} / {need:.1f} GB")
    if need:
        threading.Thread(target=mon, daemon=True).start()
    def fetch(rel):
        for attempt in range(1, 4):
            try:
                hf_hub_download(repo_id=_REPO_HF, filename=rel, local_dir=LTX25NB_MODELS); return rel
            except Exception as e:
                if attempt == 3: raise
                _l25(f"⚠️ {rel}: {e} — reintento {attempt}/3"); time.sleep(5 * attempt)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for rel in list(pool.map(fetch, [r for r, _ in todo] + [s for s in _SMALL if not have(s)])):
                _l25(f"✅ {os.path.basename(rel)}")
    finally:
        done.set()
    shutil.rmtree(os.path.join(LTX25NB_MODELS, ".cache"), ignore_errors=True)

def ltx25nb_prepare(force=False):
    """Idempotente: deja listo Wan2GP-2.5 + venv + pesos + script. No toca LTX-2.3 ni nada del flujo."""
    if _LTX25NB_READY["ok"] and not force and os.path.exists(LTX25NB_SCRIPT):
        return
    os.makedirs(LTX25NB_BASE, exist_ok=True)
    _l25_setup_repo()
    _l25_setup_venv()
    _l25_download_models()
    src = os.path.join(os.path.dirname(_gt_pkg.__file__), "ltx25_nb", "engine.py")
    shutil.copyfile(src, LTX25NB_SCRIPT)
    _LTX25NB_READY["ok"] = True
    _l25("✅ Entorno aislado listo.")

def ltx25nb_paths():
    """Dict que la UI exige tras «Descargar» (equivale al de LTX-2.3)."""
    ltx25nb_prepare()
    return {"transformer": f"{LTX25NB_MODELS}/{_BIG[0][0]}", "encoder": f"{LTX25NB_MODELS}/{_BIG[1][0]}",
            "video_vae": f"{LTX25NB_MODELS}/{_BIG[4][0]}", "audio_vae": f"{LTX25NB_MODELS}/{_BIG[8][0]}",
            "embeddings_connector": f"{LTX25NB_MODELS}/{_BIG[3][0]}",
            "_preset": "LTX-2.5 22B Distilled INT8 (2×T4, 8 steps)", "_steps": 8, "_cfg": 1.0,
            "_vram_estimado": 19, "_tipo": "distilled"}

def ltx25nb_status_text():
    p = ltx25nb_paths()
    return "\n".join([f"✅ LTX-2.5 listo (aislado en {LTX25NB_BASE}):",
                      f"  Transformer: {os.path.basename(p['transformer'])}", f"  Encoder:     {os.path.basename(p['encoder'])}",
                      f"  Pesos en:    {LTX25NB_MODELS}", f"  Steps: 8 | Resoluciones: 480p … 768p, 1080p",
                      f"  Disco libre: {shutil.disk_usage(LTX25NB_MODELS).free / 1024**3:.1f} GB",
                      f"  El modelo se carga al 1er clip y se libera tras {LTX25_IDLE_S:.0f}s sin trabajo."])

def ltx25nb_diag():
    try:
        ltx25nb_prepare()
        r = subprocess.run([LTX25NB_PY, "-c", _L25_CHECK], capture_output=True, text=True, timeout=900, cwd=LTX25NB_REPO)
        return f"✅ Entorno LTX-2.5 OK (venv aislado): {r.stdout.strip()}" if r.returncode == 0 else f"❌ {(r.stderr or '')[-1500:]}"
    except Exception as e:
        return f"❌ {e}"

# ═══════════════════════════════════════════════════════════════
# Backend: worker persistente (el modelo queda cargado entre clips)
# ═══════════════════════════════════════════════════════════════
_L25_NOISE = ("absl::InitializeLog", "Unable to register cu", "computation placer", "MessageFactory", "GetPrototype",
              "Attempting to register factory", "UserWarning", "warnings.warn", "FutureWarning")

class _LTX25NBBackend:
    _is_ltx25nb = True
    def __init__(self, base):
        self._base, self._proc, self._lock = base, None, threading.RLock()
        self._ready, self._done = threading.Event(), queue.Queue()
        self._tail = collections.deque(maxlen=60)
        self._busy, self._last, self._watch = False, time.time(), None
    def is_available(self):
        return True
    def _alive(self):
        return self._proc is not None and self._proc.poll() is None

    def _reader(self, proc):
        last_txt = ""
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").replace("\r", "\n").strip().splitlines()
            for l in [x.strip() for x in line if x.strip()]:
                if l.startswith("AIQ|READY"):
                    self._ready.set()
                elif l.startswith("AIQ|PROG|"):
                    _, _, frac, txt = (l.split("|", 3) + ["", ""])[:4]
                    try: pct = float(frac) * 100
                    except ValueError: pct = 0
                    _write_progress({"status": txt, "active": True, "pct": pct})
                    if txt != last_txt:
                        log(f"[LTX25] {txt}"); last_txt = txt
                elif l.startswith("AIQ|DONE|"):
                    self._done.put(l.split("|", 2)[2])
                elif not any(n in l for n in _L25_NOISE):
                    self._tail.append(l); log(f"  {l}")
        rc = proc.wait()
        if proc is self._proc:                                     # caída real (no un apagado pedido por nosotros)
            self._done.put(json.dumps({"ok": False, "path": "", "status": f"el motor se detuvo (rc={rc})"}))
        self._ready.set()

    def _start(self, _heal=3):
        ltx25nb_prepare()
        self._tail.clear()
        for p in psutil.process_iter(["pid", "cmdline"]):           # restos de una sesión anterior
            try:
                if any("run_ltx25nb_worker.py" in a for a in (p.info["cmdline"] or [])): p.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        env = os.environ.copy()
        for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "LD_PRELOAD"):      # nada del entorno principal ni de otros motores
            env.pop(k, None)
        env["PYTHONNOUSERSITE"] = "1"
        env["TMPDIR"] = _pip_env(LTX25NB_BASE)["TMPDIR"]
        for _k, _d in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("XDG_CACHE_HOME", "cache")):
            os.makedirs(f"{LTX25NB_BASE}/{_d}", exist_ok=True); env[_k] = f"{LTX25NB_BASE}/{_d}"       # /root puede estar en solo lectura
        env["PATH"] = os.path.dirname(LTX25NB_PY) + os.pathsep + env.get("PATH", "")
        env.pop("CUDA_VISIBLE_DEVICES", None)                       # las dos T4, como el notebook
        env.update(LTX25NB_WAN2GP=LTX25NB_REPO, LTX25NB_OUT=LTX25NB_OUT, LTX25_MODELS_DIR=LTX25NB_MODELS,
                   PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore", TQDM_DISABLE="1", HF_HUB_ENABLE_HF_TRANSFER="0",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
        os.makedirs(LTX25NB_OUT, exist_ok=True)
        self._ready.clear()
        while not self._done.empty(): self._done.get_nowait()
        _write_progress({"status": "⏳ Cargando LTX-2.5 (unos minutos, solo al inicio de la tanda)...", "active": True, "step": 0, "total": 8, "pct": 0})
        _l25("Cargando el modelo (INT8 + tensor-parallel 2×T4)...")
        self._proc = subprocess.Popen([LTX25NB_PY, "-u", LTX25NB_SCRIPT], cwd=LTX25NB_REPO, env=env, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        threading.Thread(target=self._reader, args=(self._proc,), daemon=True).start()
        t0 = time.time()
        while not self._ready.wait(5):
            if time.time() - t0 > 1800:
                self.shutdown(); raise RuntimeError("[LTX-2.5] timeout cargando el modelo.")
        if not self._alive():
            tail = "\n".join(self._tail)
            mod, pkg = _l25_missing(tail)
            if mod and _heal > 0:                      # módulo suelto: se instala en el venv y se reintenta
                _l25(f"falta el módulo '{mod}' → instalo {pkg} y reintento")
                _l25_pip([sys.executable, "-m", "pip", "--python", LTX25NB_PY], ["-c", os.path.join(LTX25NB_BASE, "constraints.txt"), pkg])
                return self._start(_heal - 1)
            raise RuntimeError(f"[LTX-2.5] El motor no arrancó:\n{tail[-2000:]}")
        _l25(f"✅ Modelo listo ({time.time() - t0:.0f}s)")
        if self._watch is None or not self._watch.is_alive():
            self._watch = threading.Thread(target=self._idle_loop, daemon=True); self._watch.start()

    def _idle_loop(self):
        while self._alive():
            time.sleep(15)
            if not self._busy and time.time() - self._last > LTX25_IDLE_S:
                _l25(f"Inactivo {LTX25_IDLE_S:.0f}s → libero GPUs/RAM (se recarga solo en el próximo clip).")
                self.shutdown(); return

    def _send(self, obj):
        self._proc.stdin.write((json.dumps(obj) + "\n").encode()); self._proc.stdin.flush()

    def shutdown(self):
        p = self._proc
        if p is not None and p.poll() is None:
            try: self._send({"op": "quit"})
            except Exception: pass
            try: p.wait(timeout=20)
            except Exception:
                try: p.kill()
                except Exception: pass
        self._proc = None

    def stop_current(self):
        if self._alive():
            try: self._send({"op": "stop"})
            except Exception: pass

    def generate(self, prompt="", image_path=None, audio_path=None, num_frames=121, width=1152, height=704,
                 seed=-1, steps=8, cfg=1.0, fps=24, audio_cfg=1.0, input_video_strength=0.8,
                 denoise_strength=1.0, output_path=None):
        with self._lock:
            self._busy = True
            try:
                if not self._alive():
                    self._start()
                if seed < 0:
                    seed = random.randint(0, 2**31 - 1)
                mode = "A2V (lipsync)" if audio_path else ("I2V" if (image_path and os.path.exists(image_path)) else "T2V")
                _l25(f"{mode} | {width}x{height} | {num_frames}f@{fps}fps | seed={seed}")
                _write_progress({"status": f"⏳ LTX-2.5 {mode}...", "active": True, "step": 0, "total": 8, "pct": 0})
                t0 = time.time()
                while not self._done.empty(): self._done.get_nowait()
                self._send({"op": "job", "prompt": prompt, "image_path": image_path or "", "audio_path": audio_path or "",
                            "width": int(width), "height": int(height), "num_frames": int(num_frames),
                            "steps": min(8, int(steps or 8)), "seed": int(seed), "audio_cfg": float(audio_cfg or 1.0)})
                try:
                    res = json.loads(self._done.get(timeout=3600))
                except queue.Empty:
                    self.shutdown(); raise RuntimeError("[LTX-2.5] timeout generando el clip.")
                path = res.get("path") or ""
                if not res.get("ok") or not os.path.exists(path):
                    _write_progress({"status": "❌ Error LTX-2.5", "active": False})
                    raise RuntimeError(f"LTX-2.5 falló: {res.get('status', '')}\n" + "\n".join(list(self._tail)[-15:]))
                out = self._base._resolve_output_path(output_path)
                shutil.move(path, out)
                if os.path.getsize(out) < 50_000:
                    raise RuntimeError(f"Video LTX-2.5 no válido: {out}")
                el = time.time() - t0
                _write_progress({"status": f"✅ Completado en {el:.1f}s", "active": False, "pct": 100, "path": out})
                _l25(f"✅ {el:.1f}s → {out} ({os.path.getsize(out)//1024} KB)")
                return out
            finally:
                self._busy, self._last = False, time.time()

# ── Router: la selección «LTX_ENGINE» manda; con "2.3" (defecto) todo sigue exactamente igual ──
_LTX25NB = _LTX25NBBackend(get_ltx_backend())      # el router delega _resolve_output_path en el motor base
def _ltx_router_cur(self):
    if globals().get("LTX_ENGINE") == "2.5":
        return _LTX25NB
    return self._v23 if LTX_VERSION == "2.3" else self._base
_LTXRouter._cur = _ltx_router_cur
atexit.register(lambda: _LTX25NB.shutdown())

def ltx_engine_set(label):
    """Llamada desde la UI (radio). Acepta la etiqueta o '2.3'/'2.5'. Al volver a 2.3 libera las GPUs del 2.5."""
    global LTX_ENGINE
    LTX_ENGINE = "2.5" if "2.5" in str(label) else "2.3"
    if LTX_ENGINE == "2.3":
        _LTX25NB.shutdown()
    log(f"[LTX-UI] motor LTX = {LTX_ENGINE}")
    return (f"Motor activo: {LTX_ENGINE_LABELS[LTX_ENGINE]}. Pulsa «Descargar e inicializar LTX» para dejarlo listo."
            if LTX_ENGINE == "2.5" else f"Motor activo: {LTX_ENGINE_LABELS['2.3']}.")

log(f"CELDA 14c COMPLETADA — motor LTX seleccionado: {LTX_ENGINE} (2.5 = defecto; 2.3 seleccionable desde la UI)")
