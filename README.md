# 🎤 Got Talent — Versión vast.ai (Jupyter, 1× RTX 5090)

Cambios vs Kaggle: rutas `/kaggle/working→/workspace`, `/kaggle/tmp→/workspace/tmp`; **sin compilaciones C++** (sd-cli y qwen-tts.cpp eliminados de la celda 1); Qwen3-TTS = paquete Python `qwen-tts` en venv aislado (celda 6, float16+SDPA); LTX 2.5 con la 5090 (transformer INT8 entero en VRAM, sin tensor-parallel). Imagen (H3/Qwen-Image) y LTX 2.3 siguen en el código pero sin uso.

```python
# 1) solo sesión nueva (instala deps, comprueba torch cu128/sm_120 y REINICIA el kernel)
import sys; sys.path.insert(0, "/workspace/got-talent"); import gottalent; gottalent.tool("cuda")
# 2) tras el reinicio
import sys; sys.path.insert(0, "/workspace/got-talent"); import gottalent; gottalent.run()
```
Opcional antes de `run()`: `import os; os.environ["LTX25_DTYPE"]="bf16"` (BF16 nativo en Blackwell).

---
# 🎤 Got Talent — Automatización (proyecto Python)

El código de cada celda del notebook original está **intacto** en `gottalent/stages_code/` (`cNN_*.py`, NN = nº de celda original).
El runner las ejecuta en orden en el mismo espacio global que un kernel (mismos venv aislados, mismas dependencias; el proyecto **no instala nada**).
Única diferencia: en `c27_ui_principal.py` los acordeones principales son **pestañas**, y las mini-apps (YouTube, plantillas, exportar/importar, limpieza, visor) se montan como pestañas extra.

## Uso en Kaggle (2 celdas)
```python
!rm -rf /kaggle/working/got-talent && git clone -q --depth 1 https://github.com/TU_USUARIO/got-talent.git /kaggle/working/got-talent
```
```python
import sys; sys.path.insert(0, "/kaggle/working/got-talent"); import gottalent; gottalent.run()
```
**Paso 0 (celda aparte, solo en sesión nueva):** `import sys; sys.path.insert(0,"/kaggle/working/got-talent"); import gottalent; gottalent.tool("cuda")` → compila CUDA y reinicia el kernel (confirma el reinicio). Después ejecuta el paso del `run()`.

Al terminar imprime el enlace público (`share`) de la UI; ábrelo en otra pestaña (no se muestra bajo la celda).

## Opciones
- `gottalent.run(skip=[1])` salta celdas · `run(only=[27])`… · `run(desde=13)` · `run(extras=False)`
- Orden/activación: `gottalent/stages.py` (`SETUP`, `EXTRA_TABS`, `TOOLS`).
- Utilidades sueltas: `gottalent.tool("detener_ltx")`, `"diagnostico"`, `"probar_upload"`…
- Solo reabrir la UI (tras `run` previo en la misma sesión): `gottalent.launch_ui()`

## Solo a demanda
El arranque ejecuta las celdas 1-18 + 21, 22, 23 (LTX 2.3) + la UI. Las demás celdas posteriores a la 18 (fixes, diagnóstico, detener LTX, borrados…) NO se ejecutan solas: lánzalas cuando quieras con `gottalent.tool("nombre")`. Nombres en `gottalent/stages.py` (`TOOLS`).

## Mini-celdas (una por herramienta; requieren haber ejecutado antes `gottalent.run()` en la sesión)
```python
import gottalent as g; g.tool("visor")            # 🎬 visor de videos terminados (celda 0)
g.tool("youtube")      # 📺 subida a YouTube
g.tool("plantillas")   # 📦 exportar/importar plantillas
g.tool("exportar_video"); g.tool("importar_video")
g.tool("limpiador_qwen"); g.tool("limpieza")
g.tool("detener_ltx"); g.tool("diagnostico"); g.tool("probar_upload"); g.tool("auditoria_timeline")
```

## Motor de imagen (Etapa 1): MiniMax H3-Image (defecto) o Qwen-Image-2.1
- Pestaña **🖼️ ETAPA 1** → radios «Motor de imagen», «Resolución» (**2K** defecto ≈4 MP: 1536×2720 / 2720×1536 · **4K** ≈16 MP: 3072×5472 / 5472×3072) y «Velocidad» (2/4/6 pasos).
- H3-Image = motor del notebook AIQUEST (`h3_image_nb/engine.py`, generado de él): INT8 + tensor-parallel 2×T4, aislado en `/tmp/h3img` (Wan2GP fijado + venv + pesos ~29 GB en `/kaggle/tmp/h3_image_models`). Qwen-Image-2.1 (sd-cli) queda intacto como 2ª opción. Preselección sin UI: `IMG_ENGINE="qwen"`, `IMG_RES="4K"` antes de `run()`.
- Se carga al 1ª imagen y se libera solo tras `H3I_IDLE_S` s (240) o al lanzar un clip LTX (las 2 T4 son de un solo motor a la vez). A 4K, si falta VRAM el motor lo avisa: baja a 2K.

## Motor LTX: 2.5 (defecto) o 2.3
- Pestaña **⬇️ Modelos LTX** → radio «Motor LTX a usar» → **⬇️ Descargar e inicializar LTX** (descarga/prepara el motor elegido; el 2.3 no se toca; **2.5 es el defecto**).
- LTX-2.5 = motor de los notebooks AIQUEST (`ltx25_nb/engine.py`, generado de ellos): imagen→video (`generate_video`) y lipsync (`generate_avatar`), INT8 + tensor-parallel 2×T4. Vive aislado en `/tmp/ltx25nb` (Wan2GP fijado + venv + pesos ~40 GB en `/kaggle/tmp/ltx25_models`, reutiliza `/tmp/models` si ya estaban).
- El modelo se carga una vez por tanda de clips y se libera solo tras `LTX25_IDLE_S` s (240 por defecto) sin trabajo. `gottalent.tool("detener_ltx")` también lo detiene.
- Resoluciones nuevas en todos los selectores: **768p** y **1080p** (además de 720p/540p/480p). Preselección sin UI: `LTX_ENGINE = "2.3"` para volver al anterior antes de `run()`.

## Etapa 1 con H3-Image (A maestra, sin B)
- **B no se genera**: A es la imagen maestra (plano cercano + cuerpo completo en la misma imagen) y es la referencia de identidad de C/E/F/G y D.
- **D** = `[A, plantilla_closeup.png]` con el mismo prompt que C/E/F/G. Sube `plano_closeup.png` en *Assets de Plantilla* (se guarda junto a `plantilla_plano_cercano.png`). Sin ese archivo, D usa el método anterior (desde C).
- **Prompt de A editable** (acordeón en Etapa 1, casilla «Usar mi prompt de A»; botón para cargar el automático). Qwen conserva A→B intacto.
- **Galería en Etapa 1**: aparece al abrir la UI; toca una imagen y pulsa «Regenerar seleccionada».
