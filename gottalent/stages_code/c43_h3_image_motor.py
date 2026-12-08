# ═══════════════════════════════════════════════════════════════
# CELDA 14d (NUEVA): MiniMax H3-Image (motor del notebook AIQUEST) como motor de imagen por DEFECTO
#   - Qwen-Image-2.1 (sd-cli) queda intacto como 2ª opción seleccionable (IMG_ENGINE = "qwen").
#   - Resolución: 2K por defecto (~4 MP: 1536x2720 / 2720x1536) o 4K (~16 MP: 3072x5472 / 5472x3072).
#   - Corre en su PROPIO Wan2GP (commit fijado) + venv → /tmp/h3img. Nada compartido con LTX ni con Qwen.
#   - Las Celdas 5 y 27 NO cambian: se intercepta ensure_qwen_image21_models / SDQwenImage21 y se devuelve un
#     adaptador con la misma interfaz (generate_text2img / edit_with_refs). Las llamadas pasan 832x1472 o 1376x768:
#     solo se usa su orientación (vertical / horizontal) y se escala a 2K/4K.
#   - Las dos T4 son de un solo motor a la vez: antes de usar LTX se libera H3 y H3 se libera solo tras H3I_IDLE_S s.
# ═══════════════════════════════════════════════════════════════
import os, sys, re, json, time, shutil, random, subprocess, threading, queue, collections, atexit
import psutil
import gottalent as _gt_pkg

IMG_ENGINE = globals().get("IMG_ENGINE", "h3")             # "h3" (defecto) | "qwen"
IMG_ENGINE_LABELS = {"h3": "MiniMax H3-Image 20B INT8 (defecto)", "qwen": "Qwen-Image-2.1 (sd-cli)"}
IMG_RES = globals().get("IMG_RES", "2K")                   # "2K" (defecto) | "4K"
IMG_SPEED = globals().get("IMG_SPEED", 2)                  # pasos H3: 2 Turbo | 4 Balanced | 6 Quality
H3I_IDLE_S = float(os.environ.get("H3I_IDLE_S", "240"))
H3I_TEXT_ENCODER = "fast"                                  # "fast" Qwen3-VL-4B destilado | "full" Qwen3-VL-32B

H3I_BASE   = _pick_base("h3img")                                  # TODO-aislado: todo lo de H3 vive aquí
H3I_REPO   = f"{H3I_BASE}/Wan2GP"
H3I_VENV   = f"{H3I_BASE}/venv"
H3I_PY     = f"{H3I_VENV}/bin/python"
H3I_SCRIPT = f"{H3I_BASE}/run_h3img_worker.py"
H3I_OUT    = f"{H3I_BASE}/outputs"
H3I_COMMIT = "38758d3c73366422efcf609abb63cab8385f3552"    # el que fija el notebook
H3I_REV    = "b2292a57700a7cb15a27265d4493416534b20c1f"    # DeepBeepMeep/MiniMax-H3
H3I_MODELS = "/kaggle/tmp/h3_image_models" if os.path.isdir("/kaggle") else "/tmp/h3_image_models"
_H3I_READY = {"ok": False}

_H3 = "DeepBeepMeep/MiniMax-H3"
_H3_DIT = "MiniMax-H3-Image-pruned_rank8_int8_convrot.safetensors"
_H3_TE = "P-H3-Image-Qwen3-VL-4B" if H3I_TEXT_ENCODER == "fast" else "Qwen3-VL-32B-Instruct"
_H3_BIG = [(_H3_DIT, 21.07), ("minimax_h3_image/minimax_h3_image_vae_fp16.safetensors", 1.17),
           ("loras/minimax_h3_pdmd_2nfe_bf16.safetensors", 1.38),
           ((f"{_H3_TE}/P-H3-Image-Qwen3-VL-4B_int8_convrot.safetensors", 5.12) if H3I_TEXT_ENCODER == "fast"
            else (f"{_H3_TE}/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", 14.58))]
_H3_SMALL = [f"{_H3_TE}/{n}" for n in (("config.json", "tokenizer.json", "tokenizer_config.json") if H3I_TEXT_ENCODER == "fast"
             else ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "preprocessor_config.json", "chat_template.json"))]
_H3_TORCH = ["torch==2.11.0+cu128", "torchvision==0.26.0+cu128", "torchaudio==2.11.0+cu128"]   # el mismo stack aislado que LTX-2.3
_H3_PINS = ["comfy-kitchen==0.2.35", "transformers==4.54.0", "diffusers==0.36.0", "gguf==0.17.1", "optimum-quanto==0.2.7",
            "accelerate>=1.1.1", "huggingface_hub[hf_xet]<1.0", "hf_xet>=1.5.2", "sentencepiece", "soundfile",
            "ffmpeg-python", "imageio", "imageio-ffmpeg", "einops", "scipy", "numpy", "pillow", "psutil", "safetensors", "tqdm", "pyyaml", "requests"]   # = Paso 2 del notebook (+ base)
_H3_SKIP = ("torch", "torchvision", "torchaudio", "transformers", "diffusers", "huggingface", "optimum", "gguf", "accelerate", "comfy", "kernels")   # kernels (>=hub 1.x) rompe transformers 4.54; el notebook no lo instala
_H3_CHECK = ("import sys, torch, torchvision, transformers, diffusers, importlib.metadata as m;"
             "sys.path.insert(0, %r);"
             "from transformers import PreTrainedModel, AutoModelForCausalLM; import optimum.quanto, gguf, sentencepiece, accelerate;"
             "m.version('comfy-kitchen'); from mmgp import offload, quant_router;"                    # lo que importa el motor
             "print(torch.__version__, torchvision.__version__, transformers.__version__, diffusers.__version__)") % H3I_REPO

# Resoluciones por orientación: (ancho, alto), lados múltiplos de 32 (tamaños oficiales del modelo)
_H3_SIZES = {"2K": {"v": (1536, 2720), "h": (2720, 1536), "s": (2048, 2048)},
             "4K": {"v": (3072, 5472), "h": (5472, 3072), "s": (4096, 4096)}}

def _h3l(msg):
    log(f"[H3-IMG] {msg}")

# ═══════════════════════════════════════════════════════════════
# Preparación aislada: Wan2GP fijado + venv + pesos + script del worker
# ═══════════════════════════════════════════════════════════════
def _h3_run(cmd, what, timeout=1800, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"[H3-IMG] {what} falló:\n{((r.stderr or '') + (r.stdout or ''))[-1500:]}")
    return r

def _h3_pip(pc, args, timeout=3600):
    p = subprocess.Popen(pc + ["install", "--timeout", "120", "--retries", "5", "--no-warn-conflicts"] + args,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=_pip_env(H3I_BASE))
    t0, last, tail = time.time(), 0.0, []
    for l in p.stdout:
        l = l.rstrip(); tail = (tail + [l])[-40:]
        if l.startswith(("ERROR", "Successfully")) or (l.startswith(("Collecting", "Downloading")) and time.time() - last > 10):
            _h3l(f"pip: {l[:140]}"); last = time.time()
        if time.time() - t0 > timeout:
            p.kill(); raise RuntimeError("[H3-IMG] pip: timeout\n" + "\n".join(tail))
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("[H3-IMG] pip falló:\n" + "\n".join(tail))

_H3_NOISE = ("absl::InitializeLog", "Unable to register cu", "computation placer", "MessageFactory", "GetPrototype",
             "Attempting to register factory", "UserWarning", "warnings.warn", "FutureWarning")

def _h3_setup_repo():
    os.makedirs(H3I_REPO, exist_ok=True)
    g = lambda *a: subprocess.run(["git", "-C", H3I_REPO, *a], capture_output=True, text=True)
    if not os.path.isdir(os.path.join(H3I_REPO, ".git")):
        g("init", "-q"); g("remote", "add", "origin", "https://github.com/DeepBeepMeep/Wan2GP.git")
    if g("rev-parse", "HEAD").stdout.strip() != H3I_COMMIT:
        _h3l(f"Descargando Wan2GP @ {H3I_COMMIT[:10]} (carpeta aislada {H3I_REPO})...")
        r = g("fetch", "-q", "--depth", "1", "origin", H3I_COMMIT)
        if r.returncode != 0:
            raise RuntimeError("[H3-IMG] git fetch falló: " + (r.stderr or "")[-500:])
        g("reset", "-q", "--hard", "FETCH_HEAD")
    else:
        g("reset", "-q", "--hard")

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
    for _root0, _dirs0, _files0 in os.walk(H3I_REPO):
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
    _rq0 = os.path.join(H3I_REPO, "requirements.txt")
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

_H3_PIPNAME = {"cv2": "opencv-python-headless", "PIL": "pillow", "yaml": "pyyaml", "skimage": "scikit-image", "sklearn": "scikit-learn",
               "dateutil": "python-dateutil", "attr": "attrs", "google": "protobuf"}

def _h3_missing(text):
    m = re.findall(r"No module named '([A-Za-z0-9_]+)", text or "")
    return (m[-1], _H3_PIPNAME.get(m[-1], m[-1].replace("_", "-"))) if m else (None, None)

def _h3_check_heal(pc, cfile, tries=12):
    subprocess.run(pc + ["uninstall", "-y", "kernels"], capture_output=True)      # transformers lo importa si existe y exige hub>=1.x
    tried, err = set(), ""
    for _ in range(tries):
        r = subprocess.run([H3I_PY, "-c", _H3_CHECK], capture_output=True, text=True, timeout=900, cwd=H3I_REPO)
        if r.returncode == 0:
            _h3l(f"venv OK → torch/torchvision/transformers/diffusers: {r.stdout.strip()}"); return True, ""
        err = ((r.stderr or "") + (r.stdout or ""))[-1800:]
        mod, pkg = _h3_missing(err)
        if not mod or mod in tried:
            return False, err
        tried.add(mod); _h3l(f"falta el módulo '{mod}' → instalo {pkg}")
        try: _h3_pip(pc, ["-c", cfile, pkg])
        except Exception as e: return False, str(e)[-1800:]
    return False, err

def _h3_install_full(pc, cfile):
    with open(os.path.join(H3I_REPO, "requirements.txt")) as f:
        reqs = [l.rstrip("\n") for l in f if l.strip() and not l.lstrip().startswith(("#", "-", "git+")) and not l.strip().lower().startswith(_H3_SKIP)]
    reqs = ["onnxruntime-gpu>=1.22.0" if l.startswith("onnxruntime-gpu==") and "dev" in l else l for l in reqs]
    rf = os.path.join(H3I_BASE, "wan2gp_requirements.txt"); open(rf, "w").write("\n".join(reqs) + "\n")
    _h3_pip(pc, ["-c", cfile, "-r", rf])

def _h3_setup_venv():
    """venv 100% aislado (SIN system-site-packages): su propio torch/torchvision cu128 coherentes, como el de LTX-2.3."""
    marker, marker3 = os.path.join(H3I_BASE, ".deps_ok4"), os.path.join(H3I_BASE, ".deps_ok3")
    if os.path.exists(marker) and os.path.exists(H3I_PY):
        return
    if os.path.exists(marker3) and os.path.exists(H3I_PY):          # venv ya creado: solo quitar `kernels` y revalidar (sin reinstalar torch)
        subprocess.run([sys.executable, "-m", "pip", "--python", H3I_PY, "uninstall", "-y", "kernels"], capture_output=True)
        r = subprocess.run([H3I_PY, "-c", _H3_CHECK], capture_output=True, text=True, timeout=900, cwd=H3I_REPO)
        if r.returncode == 0:
            _h3l(f"venv OK → {r.stdout.strip()}"); open(marker, "w").write("ok"); return
        _h3l("⚠️ el venv sigue sin importar bien → lo rehago desde cero.")
    shutil.rmtree(H3I_VENV, ignore_errors=True)
    if H3I_BASE != "/tmp/h3img":
        shutil.rmtree("/tmp/h3img/venv", ignore_errors=True)           # venv viejo en /tmp: libera espacio
    _h3l("Creando entorno aislado (venv propio, sin paquetes del sistema)...")
    _h3_run([sys.executable, "-m", "venv", "--without-pip", H3I_VENV], "crear venv")
    pc = [sys.executable, "-m", "pip", "--python", H3I_PY]
    if subprocess.run(pc + ["--version"], capture_output=True).returncode != 0:
        raise RuntimeError("[H3-IMG] pip no soporta --python (actualiza pip).")
    _h3l("Instalando torch/torchvision cu128 en el venv (~4 GB, solo la primera vez)...")
    _h3_pip(pc, _H3_TORCH + ["--index-url", "https://download.pytorch.org/whl/cu128", "--extra-index-url", "https://pypi.org/simple"])
    r = subprocess.run([H3I_PY, "-c", "import torch,torchvision;print(torch.__version__,torchvision.__version__)"], capture_output=True, text=True)
    if r.returncode != 0 or "cu128" not in r.stdout:
        raise RuntimeError("[H3-IMG] torch del venv no importa o no es cu128:\n" + ((r.stderr or "") + (r.stdout or ""))[-800:])
    tv, vv = r.stdout.split()
    cfile = os.path.join(H3I_BASE, "constraints.txt")
    open(cfile, "w").write(f"torch=={tv.split('+')[0]}\ntorchvision=={vv.split('+')[0]}\ntorchaudio==2.11.0\n")
    _h3l(f"torch del venv: {tv} | {vv}")
    _h3l("Instalando solo lo que importa H3-Image (como el notebook)...")
    _h3_pip(pc, ["-c", cfile] + _H3_PINS)
    ok, err = _h3_check_heal(pc, cfile)               # instala al vuelo cualquier módulo suelto que falte
    if not ok:                                         # red de seguridad: requirements completos de Wan2GP (lento, pero probado)
        _h3l("⚠️ la instalación ligera no bastó → instalo los requirements completos de Wan2GP (más lento)...")
        _h3_install_full(pc, cfile)
        _h3_pip(pc, ["-c", cfile] + _H3_PINS)          # reimpone nuestras versiones por encima
        ok, err = _h3_check_heal(pc, cfile)
    if not ok:
        raise RuntimeError("[H3-IMG] El venv no importa lo necesario:\n" + err)
    open(marker, "w").write("ok")

def _h3_download_models():
    from huggingface_hub import hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(H3I_MODELS, exist_ok=True)
    attached = {}
    if os.path.isdir("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            for f in files:
                attached.setdefault(f, os.path.join(root, f))
    def have(rel):
        d = os.path.join(H3I_MODELS, rel)
        return os.path.exists(d) and os.path.getsize(d) > 0
    def reuse(rel):                                   # dataset adjunto → symlink, sin copiar
        src = attached.get(os.path.basename(rel))
        if src and os.path.getsize(src) > 1024 * 1024:
            d = os.path.join(H3I_MODELS, rel); os.makedirs(os.path.dirname(d), exist_ok=True)
            if os.path.lexists(d): os.remove(d)
            os.symlink(src, d); return True
        return False
    todo = [(rel, gb) for rel, gb in _H3_BIG if not have(rel) and not reuse(rel)]
    need = sum(gb for _, gb in todo)
    free = shutil.disk_usage(H3I_MODELS).free / 1024**3
    if need:
        _h3l(f"Descargando {need:.1f} GB de pesos a {H3I_MODELS} ({free:.0f} GB libres)...")
        if need > free - 2:
            raise RuntimeError(f"[H3-IMG] Falta espacio: se necesitan {need:.0f} GB y hay {free:.0f} GB libres. "
                               f"Libera disco (pestaña 🧹 Limpieza) o usa Qwen-Image-2.1 y reintenta.")
    done = threading.Event()
    def _used():
        t = 0
        for r, _, fs in os.walk(H3I_MODELS):
            for f in fs:
                try:
                    if not os.path.islink(os.path.join(r, f)): t += os.path.getsize(os.path.join(r, f))
                except OSError:
                    pass
        return t
    def mon():
        base = _used()
        while not done.wait(30):
            _h3l(f"⬇️ {(_used() - base) / 1e9:.1f} / {need:.1f} GB")
    if need:
        threading.Thread(target=mon, daemon=True).start()
    def fetch(rel):
        for attempt in range(1, 4):
            try:
                hf_hub_download(repo_id=_H3, filename=rel, revision=H3I_REV, local_dir=H3I_MODELS); return rel
            except Exception as e:
                if attempt == 3: raise
                _h3l(f"⚠️ {rel}: {e} — reintento {attempt}/3"); time.sleep(5 * attempt)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for rel in list(pool.map(fetch, [r for r, _ in todo] + [s for s in _H3_SMALL if not have(s)])):
                _h3l(f"✅ {os.path.basename(rel)}")
    finally:
        done.set()
    shutil.rmtree(os.path.join(H3I_MODELS, ".cache"), ignore_errors=True)

def h3img_prepare(force=False):
    """Idempotente: deja listo Wan2GP + venv + pesos + script de H3-Image. No toca LTX ni Qwen."""
    if _H3I_READY["ok"] and not force and os.path.exists(H3I_SCRIPT):
        return
    os.makedirs(H3I_BASE, exist_ok=True)
    _h3_setup_repo()
    _h3_setup_venv()
    _h3_download_models()
    shutil.copyfile(os.path.join(os.path.dirname(_gt_pkg.__file__), "h3_image_nb", "engine.py"), H3I_SCRIPT)
    _H3I_READY["ok"] = True
    _h3l("✅ Entorno aislado listo.")

# ═══════════════════════════════════════════════════════════════
# Backend: worker persistente (el modelo queda cargado entre imágenes)
# ═══════════════════════════════════════════════════════════════
class _H3ImageBackend:
    def __init__(self):
        self._proc, self._lock = None, threading.RLock()
        self._ready, self._done = threading.Event(), queue.Queue()
        self._tail = collections.deque(maxlen=60)
        self._busy, self._last, self._watch = False, time.time(), None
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
                        log(f"[H3-IMG] {txt}"); last_txt = txt
                elif l.startswith("AIQ|DONE|"):
                    self._done.put(l.split("|", 2)[2])
                elif not any(n in l for n in _H3_NOISE):
                    self._tail.append(l); log(f"  {l}")
        rc = proc.wait()
        if proc is self._proc:
            self._done.put(json.dumps({"ok": False, "path": "", "status": f"el motor se detuvo (rc={rc})"}))
        self._ready.set()

    def _start(self, _heal=3):
        h3img_prepare()
        self._tail.clear()
        try: _LTX25NB.shutdown()                                     # las 2 T4 son de un solo motor a la vez
        except Exception: pass
        for p in psutil.process_iter(["pid", "cmdline"]):
            try:
                if any("run_h3img_worker.py" in a for a in (p.info["cmdline"] or [])): p.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        env = os.environ.copy()
        for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "LD_PRELOAD"):      # nada del entorno principal ni de otros motores
            env.pop(k, None)
        env["PYTHONNOUSERSITE"] = "1"
        env["TMPDIR"] = _pip_env(H3I_BASE)["TMPDIR"]
        for _k, _d in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("XDG_CACHE_HOME", "cache")):
            os.makedirs(f"{H3I_BASE}/{_d}", exist_ok=True); env[_k] = f"{H3I_BASE}/{_d}"       # /root puede estar en solo lectura
        env["PATH"] = os.path.dirname(H3I_PY) + os.pathsep + env.get("PATH", "")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.update(H3I_WAN2GP=H3I_REPO, H3I_OUT=H3I_OUT, H3I_MODELS_DIR=H3I_MODELS, H3I_DIT_FILE=_H3_DIT,
                   H3I_EXAMPLES_DIR=os.path.join(H3I_MODELS, "examples"), H3I_TEXT_ENCODER=H3I_TEXT_ENCODER,
                   PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore", TQDM_DISABLE="1", HF_HUB_ENABLE_HF_TRANSFER="0",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false",
                   PYTHONNOUSERSITE="1")
        os.makedirs(H3I_OUT, exist_ok=True)
        self._ready.clear()
        while not self._done.empty(): self._done.get_nowait()
        _write_progress({"status": "⏳ Cargando H3-Image (~3 min, solo al inicio de la tanda)...", "active": True, "pct": 0})
        _h3l("Cargando el modelo (INT8 + tensor-parallel 2×T4)...")
        self._proc = subprocess.Popen([H3I_PY, "-u", H3I_SCRIPT], cwd=H3I_REPO, env=env, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        threading.Thread(target=self._reader, args=(self._proc,), daemon=True).start()
        t0 = time.time()
        while not self._ready.wait(5):
            if time.time() - t0 > 1800:
                self.shutdown(); raise RuntimeError("[H3-IMG] timeout cargando el modelo.")
        if not self._alive():
            tail = chr(10).join(self._tail)
            mod, pkg = _h3_missing(tail)
            if mod and _heal > 0:                      # módulo suelto: se instala en el venv de H3 y se reintenta
                _h3l(f"falta el módulo '{mod}' → instalo {pkg} y reintento")
                _h3_pip([sys.executable, "-m", "pip", "--python", H3I_PY], ["-c", os.path.join(H3I_BASE, "constraints.txt"), pkg])
                return self._start(_heal - 1)
            raise RuntimeError(f"[H3-IMG] El motor no arrancó:\n{tail[-2000:]}")
        _h3l(f"✅ Modelo listo ({time.time() - t0:.0f}s)")
        if self._watch is None or not self._watch.is_alive():
            self._watch = threading.Thread(target=self._idle_loop, daemon=True); self._watch.start()

    def _idle_loop(self):
        while self._alive():
            time.sleep(15)
            if not self._busy and time.time() - self._last > H3I_IDLE_S:
                _h3l(f"Inactivo {H3I_IDLE_S:.0f}s → libero GPUs/RAM (se recarga solo en la próxima imagen).")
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

    def generate(self, prompt, refs, out_png, width, height, seed=-1, speed_steps=2):
        with self._lock:
            self._busy = True
            try:
                if not self._alive():
                    self._start()
                if seed is None or int(seed) < 0:
                    seed = random.randint(0, 2**31 - 1)
                _h3l(f"{'edit ' + str(len(refs)) + ' ref' if refs else 'T2I'} | {width}x{height} | {speed_steps} steps | seed={seed}")
                _write_progress({"status": "⏳ H3-Image...", "active": True, "pct": 0})
                t0 = time.time()
                while not self._done.empty(): self._done.get_nowait()
                self._send({"op": "job", "prompt": prompt, "refs": list(refs or []), "width": int(width), "height": int(height),
                            "speed_steps": int(speed_steps), "seed": int(seed),
                            "out_dir": os.path.dirname(os.path.abspath(out_png))})
                try:
                    res = json.loads(self._done.get(timeout=3600))
                except queue.Empty:
                    self.shutdown(); raise RuntimeError("[H3-IMG] timeout generando la imagen.")
                path = res.get("path") or ""
                if not res.get("ok") or not os.path.exists(path):
                    _write_progress({"status": "❌ Error H3-Image", "active": False})
                    raise RuntimeError(f"H3-Image falló: {res.get('status', '')}\n" + "\n".join(list(self._tail)[-15:]))
                os.makedirs(os.path.dirname(out_png), exist_ok=True)
                shutil.move(path, out_png)
                if os.path.getsize(out_png) < 5000:
                    raise RuntimeError("No se generó PNG válido.")
                _write_progress({"status": f"✅ Completado en {time.time() - t0:.1f}s", "active": False, "pct": 100, "path": out_png})
                _h3l(f"✅ {time.time() - t0:.1f}s → {out_png} ({os.path.getsize(out_png)//1024} KB)")
                return out_png
            finally:
                self._busy, self._last = False, time.time()

_H3IMG = _H3ImageBackend()
atexit.register(lambda: _H3IMG.shutdown())

# Antes de cualquier clip LTX (2.3 o 2.5) se libera H3 (comparten las 2 T4); con IMG_ENGINE="qwen" no hay ningún cambio.
if not getattr(_LTXRouter._cur, "_h3_wrapped", False):
    _h3_prev_cur = _LTXRouter._cur
    def _h3_safe_cur(self):
        if _H3IMG._alive() and not _H3IMG._busy:
            _H3IMG.shutdown()
        return _h3_prev_cur(self)
    _h3_safe_cur._h3_wrapped = True
    _LTXRouter._cur = _h3_safe_cur

def _h3_edit_prompt(prompt, n_refs):
    """H3-Image edita con instrucciones que nombran las fotos como <Picture N> y dicen qué se conserva (guía del notebook).
    Los prompts de Qwen ("imagen 1/2") se traducen; los prompts de Got Talent no se modifican en sus etapas."""
    t = re.sub(r"(?i)\b(?:de |en )?(?:la |el )?(?:imagen|foto)\s*([1-4])\b", lambda m: m.group(0)[:m.start(1) - m.start(0)].rstrip("0123456789 ")
               .replace("imagen", "").replace("foto", "").rstrip() + f" <Picture {m.group(1)}>", prompt)
    if n_refs == 1:
        # H3 usa la foto como REFERENCIA y compone lo que el prompt describe: hay que describir el encuadre NUEVO (un "todo igual" produce una copia).
        low = prompt.lower()
        same = ("The exact same person as in <Picture 1>: identical face, hair, skin tone, age, outfit, shoes and the microphone in the right hand. ")
        if "cuerpo" in low or "zapatos" in low:
            shot = ("A NEW wide full-body photograph, vertical 9:16: the camera is pulled far back so the WHOLE body is visible from the top of the head "
                    "down to the shoes, standing, feet and shoes fully in frame, the head much smaller in the frame than in <Picture 1>. "
                    "Same background style and lighting as <Picture 1>. ")
        elif "cercano" in low or "closeup" in low or "close-up" in low:
            shot = ("A NEW much closer close-up photograph: the camera moves much nearer so the face and shoulders fill most of the frame, "
                    "with more skin and eye detail than in <Picture 1>. Same scene, lighting and background style as <Picture 1>, with natural depth of field. ")
        else:
            shot = "A NEW photograph with the framing described below. "
        return (same + shot + "Requested shot: " + t.strip() + " It must NOT be a copy of <Picture 1>: the framing is clearly different. "
                "Photorealistic, highly detailed.")
    return ("<Picture 1> is the person/subject to keep and <Picture 2> is the scene to edit. " + t.strip() + " "
            "The person keeps the identical face, hair, skin tone, body and outfit of <Picture 1>. "
            "The rest of <Picture 2> (stage, signs, lights, audience, camera angle) stays EXACTLY the same. Photorealistic.")

class _H3ImageAdapter:
    """Misma interfaz que SDQwenImage21: la Celda 5 y la UI no cambian."""
    def _size(self, w, h):
        k = "s" if int(w) == int(h) else ("v" if int(h) > int(w) else "h")
        return _H3_SIZES.get(IMG_RES, _H3_SIZES["2K"])[k]
    def generate_text2img(self, prompt, out_png, w, h, steps, cfg, seed=-1, **kw):
        W, H = self._size(w, h)
        return _H3IMG.generate(prompt, [], out_png, W, H, seed, IMG_SPEED)
    def edit_with_refs(self, prompt, refs, out_png, w, h, steps, cfg, seed=-1, **kw):
        W, H = self._size(w, h)
        # Edición real: modo "Use the selected size" del notebook (video_prompt_type "I"; el otro modo "KI" toma la foto 1 como
        # objetivo y no edita) y mínimo 4 pasos (Turbo de 2 pasos pierde fidelidad de identidad al editar).
        return _H3IMG.generate(_h3_edit_prompt(prompt, len(refs)), refs, out_png, W, H, seed, max(int(IMG_SPEED), 4))

if not getattr(ensure_qwen_image21_models, "_h3_wrapped", False):
    _ORIG_ENSURE_QWEN, _ORIG_SDQWEN = ensure_qwen_image21_models, SDQwenImage21
    def ensure_qwen_image21_models(*a, **k):
        if IMG_ENGINE == "h3":
            h3img_prepare(); return {"_h3": True}
        return _ORIG_ENSURE_QWEN(*a, **k)
    ensure_qwen_image21_models._h3_wrapped = True
    def SDQwenImage21(sdcli_path, model_paths):
        if isinstance(model_paths, dict) and model_paths.get("_h3"):
            return _H3ImageAdapter()
        return _ORIG_SDQWEN(sdcli_path, model_paths)

def img_engine_set(label):
    """UI (radio): acepta la etiqueta o 'h3'/'qwen'. Al pasar a Qwen libera las GPUs de H3."""
    global IMG_ENGINE
    IMG_ENGINE = "qwen" if "qwen" in str(label).lower() else "h3"
    if IMG_ENGINE == "qwen":
        _H3IMG.shutdown()
    log(f"[IMG-UI] motor de imagen = {IMG_ENGINE}")
    return f"Motor de imagen activo: {IMG_ENGINE_LABELS[IMG_ENGINE]}."

def img_res_set(label):
    global IMG_RES
    IMG_RES = "4K" if "4K" in str(label) else "2K"
    log(f"[IMG-UI] resolución imagen = {IMG_RES}")
    return f"Resolución activa: {IMG_RES} ({'~16 MP' if IMG_RES == '4K' else '~4 MP'}) — solo aplica a H3-Image."

def img_speed_set(label):
    global IMG_SPEED
    IMG_SPEED = 6 if "6" in str(label) else (4 if "4" in str(label) else 2)
    return f"Velocidad H3: {IMG_SPEED} pasos."

log(f"CELDA 14d COMPLETADA — motor de imagen: {IMG_ENGINE} ({IMG_RES}); Qwen-Image-2.1 disponible como 2ª opción")
