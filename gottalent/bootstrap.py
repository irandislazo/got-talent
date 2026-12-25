"""Preparación del entorno principal (vast.ai, 1× RTX 5090).

Todo se instala con `sys.executable -m pip`, es decir, en el MISMO Python que ejecuta el kernel.
(El `pip` suelto del PATH puede apuntar a otro Python en vast.ai: ese era el origen de
`ModuleNotFoundError: No module named 'soundfile'`.)

Es idempotente: si todo está instalado solo hace comprobaciones (segundos) y no toca nada.
"""
import importlib, importlib.util, os, shutil, subprocess, sys, time

WORKSPACE = "/workspace"
TMP = f"{WORKSPACE}/tmp"
WAN2GP_DIR = f"{WORKSPACE}/Wan2GP"
WAN2GP_REPO = "https://github.com/deepbeepmeep/Wan2GP"
WAN2GP_COMMIT = "b8b18f8114e432eea8f3d7e853a51dd91fa99571"
WAN2GP_MARK = f"{WAN2GP_DIR}/models/ltx2/ltx2_handler.py"

# (módulo a importar, requisito pip). Se ejecutan en este orden.
PIP_GROUPS = [
    ("base",    [("openai", "openai"), ("edge_tts", "edge-tts"), ("gradio", "gradio>=6.0.0,<7.0.0"),
                 ("psutil", "psutil"), ("requests", "requests"), ("PIL", "pillow"),
                 ("IPython", "ipython"), ("huggingface_hub", "huggingface_hub")]),
    ("whisper", [("faster_whisper", "faster-whisper"), ("ctranslate2", "ctranslate2>=4.5.0"), ("av", "av==18.1.0")]),
    ("audio",   [("soundfile", "soundfile"), ("librosa", "librosa"), ("sox", "sox"), ("numba", "numba>=0.61.0")]),
    ("datos",   [("pandas", "pandas>=2.2.3"), ("nltk", "nltk"), ("omegaconf", "omegaconf>=2.3.0"),
                 ("langdetect", "langdetect"), ("mmgp", "mmgp")]),
]
# pyannote/torchcodec/whisperx: se instalan como antes, pero un fallo no es fatal para el resto del flujo.
PIP_OPTIONAL = [("pyannote.audio", "pyannote.audio>=4.0.1"), ("torchcodec", "torchcodec")]


def _say(msg):
    print(msg, flush=True)


def _root_prefix():
    if hasattr(os, "geteuid") and os.geteuid() != 0 and shutil.which("sudo"):
        return ["sudo", "-n"]
    return []


def _run(cmd, fatal=True, **kw):
    """Ejecuta SIN shell (los `>=` de los requisitos no se interpretan como redirecciones)."""
    _say("→ " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        _say(((r.stderr or "") + (r.stdout or ""))[-4000:])
        if fatal:
            raise RuntimeError(f"Fallo: {' '.join(cmd)}")
    return r


def pip(*args, fatal=True):
    return _run([sys.executable, "-m", "pip", "install", "-q", *args], fatal=fatal)


def _importable(mod):
    importlib.invalidate_caches()
    try:
        return importlib.util.find_spec(mod.split(".")[0]) is not None
    except Exception:
        return False


def _sound_ok():
    """soundfile necesita libsndfile del sistema además del paquete pip."""
    try:
        import soundfile  # noqa: F401
        return True
    except Exception:
        return False


def ensure_system_packages():
    need = [b for b in ("git", "ffmpeg", "sox", "curl") if not shutil.which(b)]
    lib_ok = subprocess.run("ldconfig -p | grep -q libsndfile", shell=True).returncode == 0
    if not need and lib_ok:
        return False
    pre = _root_prefix()
    _say("→ apt: instalando git ffmpeg libsndfile1 sox ...")
    _run(pre + ["apt-get", "update", "-y"], fatal=False)
    r = _run(pre + ["apt-get", "install", "-y", "git", "ffmpeg", "libsndfile1", "sox", "curl"], fatal=False)
    if r.returncode != 0:
        _say("⚠ apt-get falló (¿sin permisos?). Si faltan ffmpeg/libsndfile instálalos a mano.")
    return True


def ensure_gpu_torch():
    """RTX 5090 = Blackwell sm_120 → torch ≥ 2.7 con cu128. El venv de Qwen hereda este torch."""
    r = _run(["nvidia-smi", "-L"], fatal=False)
    if r.returncode != 0 or not (r.stdout or "").strip():
        raise RuntimeError("No hay GPU visible (nvidia-smi). Revisa que la instancia de vast.ai tenga la RTX 5090.")
    _say((r.stdout or "").strip())
    chk = subprocess.run([sys.executable, "-c",
                          "import torch;print('sm_120' in torch.cuda.get_arch_list())"],
                         capture_output=True, text=True)
    if (chk.stdout or "").strip() == "True":
        _say("✓ torch del sistema soporta sm_120.")
        return False
    _say("→ torch sin soporte Blackwell (o sin torch): instalando torch cu128 ...")
    pip("torch", "torchvision", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cu128")
    return True


def ensure_python_deps():
    """Instala solo lo que falta. Devuelve True si instaló algo."""
    changed = False
    for name, items in PIP_GROUPS:
        missing = [req for mod, req in items if not _importable(mod)]
        if missing:
            changed = True
            _say(f"→ [{name}] faltan: {', '.join(missing)}")
            pip(*missing)
    # soundfile: el paquete puede existir pero fallar por libsndfile → reinstalar tras apt
    if not _sound_ok():
        changed = True
        _say("→ soundfile no se puede importar: reinstalando ...")
        ensure_system_packages()
        pip("--force-reinstall", "soundfile")
        if not _sound_ok():
            raise RuntimeError("soundfile sigue sin importar. Ejecuta en una celda: !apt-get install -y libsndfile1")
    if not _importable("whisperx"):
        changed = True
        pip("--no-deps", "git+https://github.com/m-bain/whisperx.git", fatal=False)
    for mod, req in PIP_OPTIONAL:
        if not _importable(mod):
            changed = True
            pip(req, fatal=False)
    return changed


def ensure_wan2gp():
    if os.path.isfile(WAN2GP_MARK):
        return False
    _say("Clonando Wan2GP ...")
    src = f"{TMP}/Wan2GP_src"
    shutil.rmtree(src, ignore_errors=True)
    _run(["git", "clone", WAN2GP_REPO, src])
    if WAN2GP_COMMIT:
        _run(["git", "-C", src, "checkout", WAN2GP_COMMIT])
    os.makedirs(WAN2GP_DIR, exist_ok=True)
    _run(["cp", "-a", f"{src}/.", f"{WAN2GP_DIR}/"])
    shutil.rmtree(src, ignore_errors=True)
    if not os.path.isfile(WAN2GP_MARK):
        raise RuntimeError("Wan2GP clonado pero falta models/ltx2/ltx2_handler.py (¿commit incorrecto?).")
    return True


def ensure_gradio6():
    """Qwen/otros pueden degradar gradio; se garantiza la 6.x que usa la UI."""
    try:
        import importlib.metadata as md
        if md.version("gradio").split(".")[0] == "6":
            return False
    except Exception:
        pass
    pip("--force-reinstall", "gradio>=6.0.0,<7.0.0")
    return True


def ensure_all(verbose=True):
    """Preparación completa e idempotente. Devuelve True si se instaló/cambió algo."""
    os.makedirs(WORKSPACE, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    t = time.time()
    changed = False
    changed |= bool(ensure_system_packages())
    changed |= bool(ensure_python_deps())
    changed |= bool(ensure_gpu_torch())
    changed |= bool(ensure_wan2gp())
    changed |= bool(ensure_gradio6())
    if verbose:
        _say(f"✓ Entorno listo ({time.time()-t:.0f}s){' — se instaló/cambió algo' if changed else ' — nada que instalar'}.")
    return changed
