# CELDA 1 (VAST.AI, RTX 5090): dependencias base + Wan2GP. Sin compilaciones C++.
# Toda la lógica vive en gottalent/bootstrap.py (idempotente, instala con el MISMO Python del kernel:
# `sys.executable -m pip`, no el `pip` suelto del PATH). Qwen3-TTS corre en el venv aislado de la Celda 6.
import os, sys, time
import gottalent.bootstrap as _bs

_changed = _bs.ensure_all()

print("\n✅ CELDA 1 COMPLETADA.")
if _changed:
    # Primera vez en esta instancia: se reinicia el kernel para empezar limpio con los paquetes nuevos.
    # Después ejecuta la celda 3 del notebook (gottalent.run()).
    print("   Se instalaron dependencias → reiniciando el kernel. Luego ejecuta la celda de gottalent.run().")
    time.sleep(2)
    os.kill(os.getpid(), 9)
else:
    print("   Todo estaba ya instalado: NO hace falta reiniciar. Ejecuta directamente gottalent.run().")
