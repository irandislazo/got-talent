# ═══════════════════════════════════════════════════════════════
# HERRAMIENTA: prueba de velocidad de E/S en disco (antes medía la
# subida al servidor web; ahora todo es local, así que se mide
# escritura/lectura directa en el working, que es lo que hace el
# pipeline al guardar clips e imágenes).
# ═══════════════════════════════════════════════════════════════
import os, time, tempfile

def probar_disco(mb=5):
    data = os.urandom(mb * 1024 * 1024)
    with tempfile.TemporaryDirectory(dir="/kaggle/working") as d:
        p = os.path.join(d, "test.bin")
        t = time.time()
        with open(p, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        up = time.time() - t
        t = time.time()
        with open(p, "rb") as f:
            _ = f.read()
        down = time.time() - t
    print(f"/kaggle/working: escritura {mb/up:6.2f} MB/s | lectura {len(data)/1024**2/down:6.2f} MB/s")

try:
    probar_disco(5)
except Exception as e:
    print(f"⚠ No se pudo medir (¿no estás en Kaggle?): {type(e).__name__}: {str(e)[:120]}")
    import sys
    p = os.path.join(tempfile.gettempdir(), "gt_io_test.bin")
    data = os.urandom(5 * 1024 * 1024)
    t = time.time(); open(p, "wb").write(data); up = time.time() - t
    t = time.time(); _ = open(p, "rb").read(); down = time.time() - t
    os.remove(p)
    print(f"{tempfile.gettempdir()}: escritura {5/up:6.2f} MB/s | lectura {5/down:6.2f} MB/s")
