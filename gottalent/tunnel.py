"""Enlace público de la UI en vast.ai.

1) Gradio `share=True` (gradio.live) necesita bajar el binario `frpc` de cdn-media.huggingface.co.
   Si esa descarga falla (red de la instancia), se reintenta aquí con curl/urllib y se verifica el SHA256.
2) Si aun así no hay enlace gradio.live, se levanta un túnel Cloudflare (trycloudflare.com) hacia el puerto de la UI.
"""
import hashlib, os, re, shutil, stat, subprocess, threading, time, urllib.request

def _say(m): print(m, flush=True)

def ensure_frpc(retries=2):
    """Deja frpc listo en la ruta donde Gradio lo busca. Devuelve True si está disponible."""
    try:
        from gradio import tunneling as t
    except Exception as e:
        _say(f"[tunnel] no se pudo importar gradio.tunneling: {e}"); return False
    if os.path.isfile(t.BINARY_PATH) and os.access(t.BINARY_PATH, os.X_OK):
        return True
    os.makedirs(os.path.dirname(t.BINARY_PATH), exist_ok=True)
    want = t.CHECKSUMS.get(t.BINARY_URL)
    tmp = t.BINARY_PATH + ".part"
    for i in range(1, retries + 1):
        try:
            _say(f"[tunnel] descargando frpc ({i}/{retries}) ...")
            if shutil.which("curl"):
                r = subprocess.run(["curl", "-fsSL", "--connect-timeout", "10", "--max-time", "120", "-o", tmp, t.BINARY_URL],
                                   capture_output=True, text=True)
                if r.returncode != 0: raise RuntimeError((r.stderr or "curl falló").strip()[:300])
            else:
                urllib.request.urlretrieve(t.BINARY_URL, tmp)
            if want and hashlib.sha256(open(tmp, "rb").read()).hexdigest() != want:
                raise RuntimeError("SHA256 no coincide")
            os.replace(tmp, t.BINARY_PATH)
            os.chmod(t.BINARY_PATH, os.stat(t.BINARY_PATH).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
            _say("[tunnel] ✅ frpc instalado"); return True
        except Exception as e:
            _say(f"[tunnel] ⚠ intento {i} falló: {e}"); time.sleep(3)
    if os.path.exists(tmp):
        try: os.remove(tmp)
        except OSError: pass
    return False

CF_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
# Un volumen añadido en /workspace puede estar montado `noexec` (→ "Permission denied" al ejecutar).
# Se prueba cada carpeta hasta encontrar una donde el binario realmente se pueda ejecutar.
CF_DIRS = ["/usr/local/bin", os.path.expanduser("~/.local/bin"), "/root/bin", "/opt", "/tmp", "/var/tmp", "/dev/shm", "/workspace/tmp"]
_CF_PROC = None
_CF_BIN = None

def _runs(path):
    try:
        r = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20)
        return r.returncode == 0
    except Exception:
        return False

def _cloudflared_path():
    """Descarga cloudflared una vez y devuelve una ruta desde la que se puede ejecutar."""
    global _CF_BIN
    if _CF_BIN and _runs(_CF_BIN):
        return _CF_BIN
    for d in CF_DIRS:                      # ¿ya está en alguna carpeta ejecutable?
        c = os.path.join(d, "cloudflared")
        if os.path.isfile(c) and _runs(c):
            _CF_BIN = c; return c
    src = None
    for d in CF_DIRS:                      # descarga en la primera carpeta escribible
        try:
            os.makedirs(d, exist_ok=True)
            c = os.path.join(d, "cloudflared")
            _say(f"[tunnel] descargando cloudflared → {c} ...")
            r = subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20", "-o", c, CF_URL],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError((r.stderr or "curl falló").strip()[:300])
            os.chmod(c, 0o755)
            if _runs(c):
                _CF_BIN = c; return c
            _say(f"[tunnel] {d} no permite ejecutar (noexec?), probando otra carpeta ...")
            src = c if src is None else src
        except Exception as e:
            _say(f"[tunnel] {d}: {e}")
    raise RuntimeError("no se encontró ninguna carpeta con permiso de ejecución para cloudflared")

def cloudflare_url(port, timeout=60):
    """Túnel rápido de Cloudflare (sin cuenta). Devuelve https://xxxx.trycloudflare.com o None."""
    global _CF_PROC
    try:
        exe = _cloudflared_path()
        if _CF_PROC and _CF_PROC.poll() is None:
            _CF_PROC.terminate()
        _CF_PROC = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        found = {}
        def _read():
            for line in _CF_PROC.stdout:
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                if m and "url" not in found: found["url"] = m.group(0)
        threading.Thread(target=_read, daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < timeout and "url" not in found and _CF_PROC.poll() is None:
            time.sleep(1)
        return found.get("url")
    except Exception as e:
        _say(f"[tunnel] ⚠ cloudflared falló: {e}")
        return None

def port_of(local_url):
    m = re.search(r":(\d+)", local_url or "")
    return int(m.group(1)) if m else 7860
