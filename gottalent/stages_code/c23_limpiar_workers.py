# ═══════════════════════════════════════════════════════════════
# CELDA 23: limpiar procesos de trabajo (motores LTX / Qwen) que
# hayan quedado colgados de una sesión anterior. No abre ni cierra
# nada externo: la UI es nativa del notebook y no usa procesos de
# servidor.
# ═══════════════════════════════════════════════════════════════
import subprocess, time

subprocess.run("pkill -f run_ltx25_worker.py || true", shell=True)
subprocess.run("pkill -f run_h3img_worker.py || true", shell=True)
subprocess.run("pkill -f qwen3_tts_worker.py || true", shell=True)
time.sleep(1)

print(subprocess.run("ps aux | grep -E 'run_ltx25|run_h3img|qwen3_tts' | grep -v grep || echo 'sin workers colgados ✅'",
                     shell=True, capture_output=True, text=True).stdout)
print(subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv 2>/dev/null || true",
                     shell=True, capture_output=True, text=True).stdout)
