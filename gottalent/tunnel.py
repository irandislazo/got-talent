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
CF_DIRS = ["/usr/local/bin", os.path.expanduser("~/.local/bin"), "/opt", "/tmp", "/var/tmp", "/dev/shm", "/workspace/tmp"]
_CF_PROC = None
_CF_BIN = None
_PG_PROC = None

def _runs(path):
    try:
        return subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20).returncode == 0
    except Exception:
        return False

def _download(url, dest, max_time=90, label="archivo"):
    """curl con límite de tiempo, aborta si la velocidad cae a ~0 y muestra el progreso cada 5 s."""
    p = subprocess.Popen(["curl", "-fsSL", "--connect-timeout", "15", "--max-time", str(max_time),
                          "--speed-limit", "20000", "--speed-time", "20", "-o", dest, url],
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    t0, last = time.time(), -1
    while p.poll() is None:
        time.sleep(5)
        sz = os.path.getsize(dest) if os.path.exists(dest) else 0
        if sz != last:
            _say(f"[tunnel]   {label}: {sz/1e6:.1f} MB ({time.time()-t0:.0f}s)"); last = sz
        else:
            _say(f"[tunnel]   {label}: sin progreso ({time.time()-t0:.0f}s) ...")
    if p.returncode != 0:
        raise RuntimeError(f"descarga de {label} falló (curl {p.returncode}): {(p.stderr.read() or '').strip()[:200]}")

def _cloudflared_path():
    """Devuelve una ruta desde la que cloudflared se pueda EJECUTAR (descarga una sola vez)."""
    global _CF_BIN
    if _CF_BIN and _runs(_CF_BIN): return _CF_BIN
    for d in CF_DIRS:
        c = os.path.join(d, "cloudflared")
        if os.path.isfile(c) and _runs(c):
            _CF_BIN = c; return c
    base = None
    for d in CF_DIRS:                                   # primera carpeta escribible
        try:
            os.makedirs(d, exist_ok=True)
            c = os.path.join(d, "cloudflared")
            _say(f"[tunnel] descargando cloudflared → {c} (máx. 90 s) ...")
            _download(CF_URL, c, 90, "cloudflared")
            base = c; break
        except PermissionError:
            continue
    if base is None:
        raise RuntimeError("no se pudo descargar cloudflared")
    os.chmod(base, 0o755)
    if _runs(base):
        _CF_BIN = base; return base
    for d in CF_DIRS:                                   # noexec: copiar a otra carpeta SIN volver a descargar
        try:
            c = os.path.join(d, "cloudflared")
            if c == base: continue
            os.makedirs(d, exist_ok=True); shutil.copy(base, c); os.chmod(c, 0o755)
            if _runs(c):
                _CF_BIN = c; return c
        except Exception:
            continue
    raise RuntimeError("ninguna carpeta permite ejecutar cloudflared (noexec)")

def _spawn_and_find(cmd, pattern, timeout, name):
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    found = {}
    def _read():
        for line in proc.stdout:
            m = re.search(pattern, line)
            if m and "url" not in found: found["url"] = m.group(0)
    threading.Thread(target=_read, daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < timeout and "url" not in found and proc.poll() is None:
        time.sleep(1)
    if "url" not in found:
        _say(f"[tunnel] {name}: sin URL tras {time.time()-t0:.0f}s"); proc.terminate()
        return None, None
    return found["url"], proc

_CF_PROCS = {}   # puerto -> proceso (un túnel por UI; lanzar una mini-app no mata el de la UI principal)

def _dns_published(host):
    """Pregunta a Cloudflare DNS-over-HTTPS (sin cachés locales). True/False, o None si no hay respuesta."""
    try:
        import json
        req = urllib.request.Request(f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
                                     headers={"accept": "application/dns-json"})
        return bool(json.loads(urllib.request.urlopen(req, timeout=5).read()).get("Answer"))
    except Exception:
        return None

def cloudflare_url(port, timeout=120):
    """Túnel rápido de Cloudflare (sin cuenta). Devuelve https://xxxx.trycloudflare.com SOLO cuando ya es accesible.
    --protocol http2: QUIC/UDP está bloqueado en muchos hosts baratos y cloudflared tarda minutos en el fallback.
    Un navegador que pide el nombre antes de que exista en DNS lo cachea como 'no existe' → se espera a publicarlo."""
    try:
        exe = _cloudflared_path()
        old = _CF_PROCS.get(port)
        if old and old.poll() is None: old.terminate()
        proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", f"http://127.0.0.1:{port}"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        _CF_PROCS[port] = proc
        try:
            import atexit; atexit.register(proc.kill)
        except Exception:
            pass
        st = {"url": None, "reg": False}
        def _read():
            for line in proc.stdout:                       # seguir drenando para que cloudflared no se bloquee
                m = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", line)
                if m and not st["url"]: st["url"] = m.group(0)
                if "Registered tunnel connection" in line: st["reg"] = True
        threading.Thread(target=_read, daemon=True).start()
        t0, reg_at = time.time(), None
        while time.time() - t0 < timeout and proc.poll() is None:
            if st["reg"] and reg_at is None: reg_at = time.time()
            if st["url"] and reg_at:
                pub = _dns_published(st["url"].split("//", 1)[1])
                if pub or (pub is None and time.time() - reg_at > 15):
                    return st["url"]
            time.sleep(2)
        _say(f"[tunnel] cloudflared: sin enlace utilizable tras {time.time()-t0:.0f}s")
        proc.terminate()
        return None
    except Exception as e:
        _say(f"[tunnel] ⚠ cloudflared falló: {e}")
        return None

def pinggy_url(port, timeout=45):
    """Respaldo SIN descargas: túnel por SSH (puerto 443) con pinggy.io. Dura 60 min (plan gratis)."""
    global _PG_PROC
    try:
        if not shutil.which("ssh"):
            pre = ["sudo", "-n"] if (hasattr(os, "geteuid") and os.geteuid() != 0 and shutil.which("sudo")) else []
            subprocess.run(pre + ["apt-get", "install", "-y", "openssh-client"], capture_output=True, text=True, timeout=120)
        if not shutil.which("ssh"):
            raise RuntimeError("no hay cliente ssh")
        if _PG_PROC and _PG_PROC.poll() is None: _PG_PROC.terminate()
        cmd = ["ssh", "-p", "443", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
               "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=15", f"-R0:127.0.0.1:{port}", "free@a.pinggy.io"]
        url, _PG_PROC = _spawn_and_find(cmd, r"https://[a-z0-9.-]+\.pinggy\.(?:link|io)", timeout, "pinggy")
        return url
    except Exception as e:
        _say(f"[tunnel] ⚠ pinggy falló: {e}")
        return None

def vast_direct_url():
    """Si el puerto 7860 está expuesto en la plantilla de vast.ai, devuelve http://IP:PUERTO_EXTERNO."""
    ip, pt = os.environ.get("PUBLIC_IPADDR"), os.environ.get("VAST_TCP_PORT_7860")
    return f"http://{ip}:{pt}" if ip and pt else None

def port_of(local_url):
    m = re.search(r":(\d+)", local_url or "")
    return int(m.group(1)) if m else 7860
