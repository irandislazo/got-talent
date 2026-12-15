# CELDA 1 (VAST.AI): dependencias base + Wan2GP. Sin compilaciones C++ (sd-cli / qwen-tts.cpp eliminados).
# Qwen3-TTS corre con el paquete Python oficial qwen-tts en el venv aislado de la Celda 6.
import os, sys, subprocess, shutil, json, time

FORCE_REBUILD_SDCPP   = False
FORCE_REBUILD_QWENTTS = False

def sh(cmd, fatal=True, cwd=None):
    print(f"→ {cmd}")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd)
    out = (r.stderr or "") + (r.stdout or "")
    if r.returncode != 0:
        print(out[-6000:])
        if fatal:
            raise RuntimeError(f"Fallo: {cmd}")
    return r

IS_KAGGLE = True   # nombre heredado; en vast.ai solo se asegura /workspace
os.makedirs("/workspace", exist_ok=True)

KAGGLE_TMP   = "/workspace/tmp"
os.makedirs(KAGGLE_TMP, exist_ok=True)

# Wan2GP/requirements.txt especifica numpy==2.1.2 y transformers==4.54.0
# sd-cli y qwen-tts son binarios C++ independientes de NumPy/transformers Python
# Ref: https://github.com/deepbeepmeep/Wan2GP/blob/main/requirements.txt
# --- SIN CONSTRAINT DE NUMPY (Wan2GP requiere numpy==2.1.2) ---
# Ref: https://github.com/deepbeepmeep/Wan2GP/blob/main/requirements.txt
C = ""

sh("apt-get update -y > /dev/null 2>&1")
sh("apt-get install -y git ffmpeg libsndfile1 sox > /dev/null 2>&1")
sh(f"pip install -q {C} openai edge-tts gradio psutil kaggle")
sh(f"pip install -q {C} faster-whisper ctranslate2>=4.5.0 \'av==18.1.0\'")
sh("pip install -q 'pyannote.audio>=4.0.1' torchcodec")
sh(f"pip install -q {C} pandas>=2.2.3 nltk omegaconf>=2.3.0")
sh("pip install -q --no-deps git+https://github.com/m-bain/whisperx.git")
# NOTA: NO instalar transformers/diffusers/huggingface_hub aquí.
# El backend TTS usa su propio pin estable de Transformers 5.9.0.
# No se instala aquí ninguna versión 4.x de Transformers.
# Qwen3-TTS Python NO se instala en el entorno principal.
# Su backend Python se ejecuta en un virtualenv aislado creado en Celda 6.
# Esto evita que Qwen cambie transformers / huggingface_hub del resto del proyecto.
sh("pip install -q 'numba>=0.61.0' 'librosa' 'soundfile' 'sox'")
sh("pip install -q mmgp")
sh("pip install -q 'numba>=0.61.0'")
sh(f"pip install -q {C} langdetect")
# comfy-cli YA NO ES NECESARIO (Wan2GP reemplaza ComfyUI para video)

# --- GPU (vast.ai / RTX 5090 = Blackwell sm_120) ---
r = sh("nvidia-smi -L", fatal=False)
if r.returncode != 0 or not (r.stdout or "").strip():
    raise RuntimeError("No hay GPU (nvidia-smi).")
print(r.stdout.strip())
# El venv de Qwen hereda el torch del sistema: debe traer kernels sm_120 (torch>=2.7 cu128).
_chk = subprocess.run([sys.executable, "-c", "import torch;print('sm_120' in torch.cuda.get_arch_list())"],
                      capture_output=True, text=True)
if (_chk.stdout or "").strip() != "True":
    print("→ torch del sistema sin soporte Blackwell: instalando torch cu128...")
    sh("pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128")
else:
    print("✓ torch del sistema soporta sm_120.")


def git_head(repo_dir):
    r = subprocess.run(f"git -C '{repo_dir}' rev-parse HEAD", shell=True, capture_output=True, text=True)
    return (r.stdout or "").strip()


"""
# ── ComfyUI (se mantiene para compatibilidad, pero NO se usa para LTX-2.5) ──
COMFYUI_DIR = "/workspace/ComfyUI"
if not os.path.isdir(COMFYUI_DIR):
    print("Instalando ComfyUI...")
    sh(f"yes | comfy --workspace='{COMFYUI_DIR}' install --nvidia", fatal=False)
else:
    print("✓ ComfyUI ya instalado.")

COMFYUI_GGUF_DIR = f"{COMFYUI_DIR}/custom_nodes/ComfyUI-GGUF"
if not os.path.isdir(COMFYUI_GGUF_DIR):
    sh(f"git clone https://github.com/city96/ComfyUI-GGUF '{COMFYUI_GGUF_DIR}'", fatal=False)
    sh(f"cd '{COMFYUI_GGUF_DIR}' && pip install -q -r requirements.txt", fatal=False)
"""

# ── Wan2GP (código fuente para LTX-2.5) ──────────────────────────────
# Sin esto, /workspace/Wan2GP/models/ltx2/ no existe en entornos nuevos.
WAN2GP_DIR    = "/workspace/Wan2GP"
WAN2GP_REPO   = "https://github.com/deepbeepmeep/Wan2GP"
WAN2GP_COMMIT = "b8b18f8114e432eea8f3d7e853a51dd91fa99571"   # ← pega aquí el hash de tu entorno que funciona (ver abajo). Vacío = main
_WAN2GP_MARK  = os.path.join(WAN2GP_DIR, "models", "ltx2", "ltx2_handler.py")

if os.path.isfile(_WAN2GP_MARK):
    print(f"✓ Wan2GP ya presente ({git_head(WAN2GP_DIR)[:10] or 'sin .git'}).")
else:
    print("Clonando Wan2GP...")
    _src = "/workspace/tmp/Wan2GP_src"
    sh(f"rm -rf '{_src}'")
    sh(f"git clone {WAN2GP_REPO} '{_src}'")
    if WAN2GP_COMMIT:
        sh(f"git -C '{_src}' checkout {WAN2GP_COMMIT}")
    os.makedirs(WAN2GP_DIR, exist_ok=True)
    # Fusiona sin pisar lo que ya haya (symlinks de models/ckpts, script, defaults)
    sh(f"cp -a '{_src}/.' '{WAN2GP_DIR}/'")
    sh(f"rm -rf '{_src}'")
    if not os.path.isfile(_WAN2GP_MARK):
        raise RuntimeError("Wan2GP clonado pero falta models/ltx2/ltx2_handler.py "
                           "(¿commit incorrecto o cambió la estructura del repo?)")
    print(f"✅ Wan2GP listo ({git_head(WAN2GP_DIR)[:10]}).")

# ── FIX CRÍTICO: Restaurar Gradio tras qwen-tts-compat ──
sh("pip install -q --force-reinstall 'gradio>=6.0.0,<7.0.0'")
print("✅ Gradio reinstalado correctamente")

print("\n✅ CELDA 1 COMPLETADA (stack TTS fijado y sin mezclar Transformers 4.x/5.x).")
print("   Qwen3-TTS Python quedará aislado en /tmp/qwen3_tts_env")
print("   Reinicia el kernel después de ejecutar todas las celdas.")
time.sleep(2)
os.kill(os.getpid(), 9)
