"""Enlace público de la UI en vast.ai.

1) Gradio `share=True` (gradio.live) necesita bajar el binario `frpc` de cdn-media.huggingface.co.
   Si esa descarga falla (red de la instancia), se reintenta aquí con curl/urllib y se verifica el SHA256.
2) Si aun así no hay enlace gradio.live, se levanta un túnel Cloudflare (trycloudflare.com) hacia el puerto de la UI.
"""
import hashlib, os, re, shutil, stat, subprocess, threading, time, urllib.request

def _say(m): print(m, flush=True)

def ensure_frpc(retries=3):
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
                r = subprocess.run(["curl", "-fsSL", "--connect-timeout", "20", "--max-time", "120", "-o", tmp, t.BINARY_URL],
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

CF_BIN = "/workspace/tmp/cloudflared"
CF_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
_CF_PROC = None

def cloudflare_url(port, timeout=60):
    """Túnel rápido de Cloudflare (sin cuenta). Devuelve https://xxxx.trycloudflare.com o None."""
    global _CF_PROC
    try:
        if not os.path.isfile(CF_BIN):
            os.makedirs(os.path.dirname(CF_BIN), exist_ok=True)
            _say("[tunnel] descargando cloudflared ...")
            r = subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20", "-o", CF_BIN, CF_URL],
                               capture_output=True, text=True)
            if r.returncode != 0: raise RuntimeError((r.stderr or "curl falló").strip()[:300])
            os.chmod(CF_BIN, 0o755)
        if _CF_PROC and _CF_PROC.poll() is None:
            _CF_PROC.terminate()
        _CF_PROC = subprocess.Popen([CF_BIN, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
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
