# ═══════════════════════════════════════════════════════════════
# CELDA 18 (v7): UI NATIVA DEL NOTEBOOK (ipywidgets) — ESTILO AIQUEST + VOZ CONCURSANTE
#
# NOVEDADES v7 (todo lo demás intacto):
#   - 🖼️ Preview con imágenes en Etapas 2 y 4 (audio + imagen, sin lipsync) y
#     🎬 «Continuar con lipsync» (reutiliza guion y audios ya validados)
#   - 🧩 Timeline por fragmentos con botón 🔄 «Regenerar lipsync (LTX)» en Etapa 2, 3 y 4
#   - 🚀 AUTOMATIZACIÓN: E2+E4 juntas · TODO con casillas para excluir etapas · solo canción
#   - 🧪 Botón de diagnóstico del entorno LTX (arregla el conflicto de huggingface_hub)
#
# CAMBIOS vs v5:
#   - Nueva sección "🎙️ Voz del Concursante" encima de Etapas 2 y 4:
#       · Subir audio → auto-transcribir → preview clonado → validar
#       · O bien: escribir descripción → VoiceDesign preview → adoptar como ref
#       · La voz adoptada clona consistentemente todo el guion
#   - Estado de voz del concursante visible en panel de progreso
#   - Auto-transcripción de jueces al arrancar Etapa 2/4
#   - Preview de audio de prueba antes de comprometerse con una voz
#   - Botón "Transcribir jueces ahora" para verificar antes de ejecutar
#   - NINGÚN cambio en funcionalidades de imagen o LTX/video
# ═══════════════════════════════════════════════════════════════


# ── HfFolder backward-compatibility patch ───────────────────
try:
    import huggingface_hub.utils as hf_utils
    if not hasattr(hf_utils, 'HfFolder'):
        class HfFolder:
            @staticmethod
            def get_token():
                try:
                    from huggingface_hub import get_token
                    return get_token() or os.environ.get('HF_TOKEN')
                except Exception:
                    return os.environ.get('HF_TOKEN')
            @staticmethod
            def save_token(token):
                pass
        setattr(hf_utils, 'HfFolder', HfFolder)
        if 'huggingface_hub.utils' in sys.modules:
            setattr(sys.modules['huggingface_hub.utils'], 'HfFolder', HfFolder)
        print("✅ HfFolder patch aplicado solo para compatibilidad legacy del proyecto")
    else:
        print(f"✅ HfFolder ya disponible (huggingface_hub {hf_utils.__name__})")
except Exception as e:
    print(f"⚠ HfFolder patch warning: {e}")



import sys
import os
import time
import json
import shutil
import re

try:
    from gottalent.ui_kit import *
except ImportError:
    from ui_kit import *   # notebook: ui_kit.py en la misma carpeta

# ── Estado global ─────────────────────────────────────────────
_UI_STATE    = load_ui_state()
_CUR_VP_DIR  = _UI_STATE.get("current_video_dir", "")
_CUR_TPL     = _UI_STATE.get("current_template_slug", "")
_LTX_PATHS   = globals().get("_LTX_PATHS", {})

def _get_vp() -> VideoProject:
    if not _CUR_VP_DIR or not os.path.isdir(_CUR_VP_DIR):
        raise RuntimeError("No hay video activo. Crea un proyecto primero.")
    return VideoProject(_CUR_VP_DIR)

def _set_vp(vp_dir: str, tpl_slug: str):
    global _CUR_VP_DIR, _CUR_TPL
    _CUR_VP_DIR = vp_dir
    _CUR_TPL    = tpl_slug
    _UI_STATE["current_video_dir"]     = vp_dir
    _UI_STATE["current_template_slug"] = tpl_slug
    save_ui_state(_UI_STATE)


# ═══════════════════════════════════════════════════════════════
# HANDLERS ETAPA 1 (sin cambios — imagen/LTX estable)
# ═══════════════════════════════════════════════════════════════

def _etapa1_common_params():
    vp = _get_vp()
    params = vp.params.get("etapa1", {})
    return {
        "vp": vp,
        "tpl": _CUR_TPL,
        "diffusion_quant": params.get("diffusion_quant", "Q8_0"),
        "encoder_quant": params.get("encoder_quant", "Q4_K_M"),
        "mmproj_quant": params.get("mmproj_quant", "Q8_0"),
        "steps_A": int(params.get("steps_A", 30)),
        "steps_edit": int(params.get("steps_edit", 30)),
        "cfg": float(params.get("cfg", 2.0)),
        "seed": int(params.get("seed", -1)),
    }


E1_A_PROMPT = {"on": False, "text": ""}   # prompt de A editable (2ª opción; el método automático sigue siendo el defecto)

def _e1_prompt_a_custom():
    return E1_A_PROMPT["text"].strip() if E1_A_PROMPT["on"] else ""

def e1_prompt_a_set(on, text):
    E1_A_PROMPT["on"], E1_A_PROMPT["text"] = bool(on), str(text or "")
    return "✏️ Se usará TU prompt de A." if (E1_A_PROMPT["on"] and E1_A_PROMPT["text"].strip()) else "🤖 Prompt automático de A."

def e1_prompt_a_cargar(personaje, edad, vestuario):
    return render_prompt_1(personaje, int(edad), str(vestuario))

def ui_etapa1_paso(key, upload_file, personaje, p_reemplazar, edad, vestuario, planos):
    """
    Genera UNA sola imagen de Etapa 1, o usa la subida manualmente.
    key: A, B, C, D, E, F, G
    """
    try:
        cp = _etapa1_common_params()
        vp, tpl = cp["vp"], cp["tpl"]
        if not tpl:
            return f"❌ Selecciona plantilla primero.", None

        img_dir = os.path.join(vp.video_dir, "etapa1_imagenes")
        os.makedirs(img_dir, exist_ok=True)

        fname_map = {
            "A": "concursante_base.png",
            "B": "concursante_cuerpo_completo.png",
            "C": "concursante_plano_cercano.png",
            "D": "concursante_closeup.png",
            "E": "concursante_plano_lejano_1.png",
            "F": "concursante_plano_lejano_2.png",
            "G": "concursante_plano_lejano_3.png",
        }
        out_path = os.path.join(img_dir, fname_map[key])

        # ── UPLOAD MANUAL: si hay archivo, copiar y saltar generación ──
        if upload_file is not None:
            src = upload_file if isinstance(upload_file, str) else getattr(upload_file, "name", "")
            if src and os.path.exists(src):
                shutil.copyfile(src, out_path)
                vp.estado.setdefault("aprobados", {})[f"etapa1_{key}"] = True
                vp.save()
                log(f"[ETAPA1] {key} subida manualmente → {out_path}")
                return f"✅ {key} cargada manualmente.", out_path
            else:
                return f"⚠ Archivo inválido para {key}.", None

        # ── GENERACIÓN CON IA ──
        mp = ensure_qwen_image21_models(cp["diffusion_quant"], cp["encoder_quant"], cp["mmproj_quant"])
        sd = SDQwenImage21(SDCLI_PATH, mp)

        W_9_16, H_9_16 = 832, 1472
        W_16_9, H_16_9 = 1376, 768

        if key == "A":
            p1 = _e1_prompt_a_custom() or render_prompt_1(personaje, int(edad), str(vestuario))
            vp.prompts.setdefault("etapa1", {})["prompt_1"] = p1
            sd.generate_text2img(p1, out_path, W_9_16, H_9_16, cp["steps_A"], cp["cfg"], seed=cp["seed"])

        elif key == "B":
            if e1_usa_h3():
                return "ℹ️ B no se usa con H3-Image: A es la imagen maestra (cerca + cuerpo completo).", None
            ref_a = os.path.join(img_dir, fname_map["A"])
            if not os.path.exists(ref_a):
                return "❌ Necesitas la imagen A primero.", None
            sd.edit_with_refs(PROMPT_2_CUERPO_COMPLETO, [ref_a], out_path, W_9_16, H_9_16, cp["steps_edit"], cp["cfg"], seed=cp["seed"])

        elif key in ("C", "E", "F", "G"):
            _idk = "A" if e1_usa_h3() else "B"
            ref_b = os.path.join(img_dir, fname_map[_idk])
            if not os.path.exists(ref_b):
                return f"❌ Necesitas la imagen {_idk} primero.", None
            if key == "C":
                tpl_img = os.path.join(cargar_plantilla(tpl)["_base_dir"], PLANTILLA_SUBDIRS["escenario_cercano"], "plantilla_plano_cercano.png")
            else:
                idx = {"E": 1, "F": 2, "G": 3}[key]
                tpl_img = os.path.join(cargar_plantilla(tpl)["_base_dir"], PLANTILLA_SUBDIRS["escenario_lejano"], f"plantilla_plano_lejano_{idx}.png")
            if not os.path.exists(tpl_img):
                return f"❌ Falta plantilla: {os.path.basename(tpl_img)}", None
            p3 = render_prompt_3(personaje, p_reemplazar)
            sd.edit_with_refs(p3, [ref_b, tpl_img], out_path, W_16_9, H_16_9, cp["steps_edit"], cp["cfg"], seed=cp["seed"])

        elif key == "D":
            tpl_d = os.path.join(cargar_plantilla(tpl)["_base_dir"], PLANTILLA_SUBDIRS["escenario_cercano"], PLANTILLA_CLOSEUP_FILE)
            ref_a = os.path.join(img_dir, fname_map["A"])
            if e1_usa_h3() and os.path.exists(tpl_d):
                if not os.path.exists(ref_a):
                    return "❌ Necesitas la imagen A primero.", None
                sd.edit_with_refs(render_prompt_3(personaje, p_reemplazar), [ref_a, tpl_d], out_path, W_16_9, H_16_9, cp["steps_edit"], cp["cfg"], seed=cp["seed"])
                vp.estado.setdefault("aprobados", {})[f"etapa1_{key}"] = os.path.exists(out_path)
                vp.save()
                return f"✅ Imagen {key} generada.", out_path
            ref_c = os.path.join(img_dir, fname_map["C"])
            if not os.path.exists(ref_c):
                return "❌ Necesitas la imagen C primero (o sube plantilla_closeup.png en Assets de Plantilla para usar H3 con A).", None
            sd.edit_with_refs(PROMPT_4_CLOSEUP, [ref_c], out_path, W_16_9, H_16_9, cp["steps_edit"], cp["cfg"], seed=cp["seed"])

        vp.estado.setdefault("aprobados", {})[f"etapa1_{key}"] = os.path.exists(out_path)
        vp.save()
        log(f"[ETAPA1] {key} generada → {out_path}")
        return f"✅ Imagen {key} generada.", out_path

    except Exception as e:
        return f"❌ Error {key}: {e}", None

def ui_etapa1_continuar_desde(start_key, personaje, p_reemplazar, edad, vestuario, planos):
    if start_key == "B" and e1_usa_h3():
        start_key = "C"
    keys_order = [k for k in ["A", "B", "C", "D", "E", "F", "G"] if not (k == "B" and e1_usa_h3())]
    try:
        idx_start = keys_order.index(start_key)
    except ValueError:
        return f"❌ Key inválida: {start_key}"
    resultados = []
    for k in keys_order[idx_start:]:
        img_dir = os.path.join(_get_vp().video_dir, "etapa1_imagenes")
        fname_map = {"A":"concursante_base.png","B":"concursante_cuerpo_completo.png",
                     "C":"concursante_plano_cercano.png","D":"concursante_closeup.png",
                     "E":"concursante_plano_lejano_1.png","F":"concursante_plano_lejano_2.png",
                     "G":"concursante_plano_lejano_3.png"}
        existing = os.path.join(img_dir, fname_map[k])
        if os.path.exists(existing) and os.path.getsize(existing) > 5000:
            resultados.append(f"{k}: ✅ ya existe")
            continue
        msg, _ = ui_etapa1_paso(k, None, personaje, p_reemplazar, edad, vestuario, planos)
        resultados.append(f"{k}: {msg}")
        if "❌" in msg:
            break
    return "\n".join(resultados)

def ui_etapa1_todo(personaje, p_reemplazar, edad, vestuario, planos,
                   dq, eq, mq, stA, stE, cfg_v, seed_v):
    if not _CUR_TPL:
        return "❌ Selecciona plantilla.", []
    try:
        vp = _get_vp()
        vp.params.setdefault("etapa1", {}).update({
            "edad": int(edad), "vestuario": str(vestuario),
            "personaje": personaje, "personaje_plantilla": p_reemplazar,
            "planos_lejanos_a_usar": int(planos),
            "diffusion_quant": dq, "encoder_quant": eq, "mmproj_quant": mq,
            "steps_A": int(stA), "steps_edit": int(stE),
            "cfg": float(cfg_v), "seed": int(seed_v),
        })
        vp.save()
        paths = etapa1_generar_imagenes(
            vp, _CUR_TPL, personaje, p_reemplazar,
            edad=int(edad), vestuario=str(vestuario),
            planos_lejanos_a_usar=int(planos),
            diffusion_quant=dq, encoder_quant=eq, mmproj_quant=mq,
            steps_A=int(stA), steps_edit=int(stE),
            cfg=float(cfg_v), seed=int(seed_v),
            prompt_A_custom=_e1_prompt_a_custom(),
        )
        gallery = [paths[k] for k in ["A","B","C","D","E","F","G"]
                   if k in paths and os.path.exists(paths[k])]
        return "✅ Etapa 1 completa.", gallery
    except Exception as e:
        return f"❌ Error: {e}", []


# ═══════════════════════════════════════════════════════════════
# HANDLERS VOZ DEL CONCURSANTE (NUEVOS — Celda 18 v6)
# ═══════════════════════════════════════════════════════════════

def ui_upload_contestant_audio(audio_file):
    """Procesa el audio subido: convierte + transcribe + actualiza estado."""
    if audio_file is None:
        return "❌ No se recibió archivo de audio.", "", "", False
    src = audio_file if isinstance(audio_file, str) else getattr(audio_file, "name", "")
    if not src or not os.path.exists(src):
        return "❌ Archivo inválido.", "", "", False
    texto, idioma, msg = process_contestant_upload(src)
    return msg, texto, idioma, bool(texto)


def ui_generate_clone_preview(ref_text_box, preview_text_box):
    """Genera preview clonando el audio subido del concursante."""
    ref_text   = ref_text_box or CONTESTANT_VOICE_STATE.get("ref_text", "")
    prev_text  = preview_text_box.strip() if preview_text_box and preview_text_box.strip() else PREVIEW_TEXT_ES
    wav_path, msg = generate_contestant_clone_preview(
        ref_wav=CONTESTANT_REF_WAV,
        ref_text=ref_text,
        preview_text=prev_text,
    )
    return msg, wav_path if wav_path and os.path.exists(wav_path) else None


def ui_generate_design_preview(design_instruct_box, preview_text_box):
    """Genera preview con VoiceDesign desde descripción texto."""
    instruct  = design_instruct_box.strip() if design_instruct_box else ""
    prev_text = preview_text_box.strip() if preview_text_box and preview_text_box.strip() else PREVIEW_TEXT_ES
    if not instruct:
        return "❌ Escribe una descripción de voz.", None
    wav_path, msg = generate_voice_design_preview(instruct, prev_text)
    return msg, wav_path if wav_path and os.path.exists(wav_path) else None


def ui_adopt_design_as_ref(design_instruct_box):
    """Adopta el preview de VoiceDesign como referencia de clonación."""
    instruct = design_instruct_box.strip() if design_instruct_box else ""
    ref_wav, msg = adopt_design_as_reference(instruct)
    return msg, True


def ui_validate_contestant_voice():
    """Marca la voz como validada."""
    ok, msg = validate_contestant_voice()
    color = "✅" if ok else "❌"
    return msg


def ui_transcribe_judges(tpl_slug):
    """Transcribe los audios de todos los jueces en la plantilla."""
    if not tpl_slug:
        return "❌ Selecciona una plantilla primero."
    resultados = []
    for i in range(1, 5):
        wav = get_juez_ref_wav(tpl_slug, i)
        if not wav or not os.path.exists(wav):
            resultados.append(f"Juez {i}: ⚠ sin audio en plantilla")
            continue
        # Verificar si ya existe transcripción
        existing = get_juez_ref_text(tpl_slug, i)
        if existing:
            resultados.append(f"Juez {i}: ✅ ya transcrito → «{existing[:60]}...»")
            continue
        texto = auto_transcribe_juez(tpl_slug, i)
        if texto:
            resultados.append(f"Juez {i}: ✅ «{texto[:70]}...»")
        else:
            resultados.append(f"Juez {i}: ❌ transcripción fallida")
    return "\n".join(resultados)


def ui_show_voice_state():
    """Muestra el estado actual de la voz del concursante."""
    state = load_contestant_voice_state()
    lines = [
        f"Modo: {state.get('mode') or 'no configurado'}",
        f"Referencia: {os.path.basename(state.get('ref_wav_path','')) or 'ninguna'}",
        f"Transcripción: «{state.get('ref_text','')[:100]}{'...' if len(state.get('ref_text',''))>100 else ''}»",
        f"Diseño: {state.get('design_instruct','')[:80] or 'N/A'}",
        f"✅ VALIDADA: {state.get('validated', False)}",
    ]
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# HANDLERS CLIPS 5s Y DEMÁS (sin cambios vs v5)
# ═══════════════════════════════════════════════════════════════

def ui_gen_5s_individual(img_key, personaje, seed_v):
    """Genera UN clip de 5s. Retorna (status, gallery_list)."""
    try:
        vp = _get_vp()
        if not _LTX_PATHS:
            return "❌ Descarga primero los modelos LTX.", []

        img_dir = os.path.join(vp.video_dir, "etapa1_imagenes")
        fname_map = {
            "E": "concursante_plano_lejano_1.png",
            "F": "concursante_plano_lejano_2.png",
            "G": "concursante_plano_lejano_3.png",
        }
        if img_key not in fname_map:
            return f"❌ Key inválida: {img_key}", []

        img_path = os.path.join(img_dir, fname_map[img_key])
        if not os.path.exists(img_path):
            return f"❌ Imagen {img_key} no existe. Genera Etapa 1 primero.", []

        out_dir = os.path.join(vp.video_dir, "etapa3_cancion", "planos_5s")
        os.makedirs(out_dir, exist_ok=True)

        prompt_str, direccion = render_prompt_5s(personaje)
        out_mp4 = os.path.join(out_dir, f"far_{img_key}_v1.mp4")

        generar_clip_5s(
            vp, img_path, prompt_str, out_mp4, _LTX_PATHS,
            seed=int(seed_v), fps=24, width=1152, height=704,  # 1280×704, 1152×704, 1920×1088
        )

        vp.estado.setdefault("etapa3", {}).setdefault("clips_5s", [])
        if out_mp4 not in vp.estado["etapa3"]["clips_5s"]:
            vp.estado["etapa3"]["clips_5s"].append(out_mp4)
        vp.save()

        log(f"[5s] {img_key} generado → {out_mp4}")

        # ── Gallery acepta list[str] de imágenes o list[tuple(path,caption)] ──
        # Para video, devolver la imagen de referencia usada como preview
        gallery_items = []
        if os.path.exists(img_path):
            gallery_items.append((img_path, f"Ref {img_key}"))
        # Añadir frame preview del video generado si existe
        preview_png = out_mp4.replace(".mp4", "_preview.png")
        if not os.path.exists(preview_png) and os.path.exists(out_mp4):
            try:
                import subprocess as _sp
                _sp.run(
                    f"ffmpeg -y -i '{out_mp4}' -vframes 1 -q:v 2 '{preview_png}'",
                    shell=True, capture_output=True, timeout=10
                )
            except Exception:
                pass
        if os.path.exists(preview_png):
            sz_kb = os.path.getsize(out_mp4) // 1024
            gallery_items.append((preview_png, f"Frame 1 — {sz_kb}KB"))

        return (f"✅ Clip 5s {img_key} generado ({direccion}) "
                f"→ {os.path.basename(out_mp4)}"), gallery_items

    except Exception as e:
        import traceback
        log(f"[UI gen_5s_{img_key}] ❌ {e}\n{traceback.format_exc()[-1000:]}")
        return f"❌ Error: {e}", []


def ui_gen_5s_todos(personaje, seed_v):
    """Genera todos los clips 5s. Retorna (status, gallery_list)."""
    try:
        vp = _get_vp()
        if not _LTX_PATHS:
            return "❌ Descarga primero los modelos LTX.", []

        clips = etapa3_paso1_generar_clips_5s(
            vp, _CUR_TPL, personaje, _LTX_PATHS, seed=int(seed_v)
        )

        # Gallery: previews de todos los clips generados
        gallery_items = []
        for clip_path in clips:
            preview = clip_path.replace(".mp4", "_preview.png")
            if not os.path.exists(preview) and os.path.exists(clip_path):
                try:
                    import subprocess as _sp
                    _sp.run(
                        f"ffmpeg -y -i '{clip_path}' -vframes 1 -q:v 2 '{preview}'",
                        shell=True, capture_output=True, timeout=10
                    )
                except Exception:
                    pass
            if os.path.exists(preview):
                sz_kb = os.path.getsize(clip_path) // 1024 if os.path.exists(clip_path) else 0
                gallery_items.append((preview, f"{os.path.basename(clip_path)} — {sz_kb}KB"))
            elif os.path.exists(clip_path.replace("far_", "").replace(".mp4", ".png")):
                gallery_items.append(clip_path.replace("far_", "").replace(".mp4", ".png"))

        return f"✅ {len(clips)} clips 5s generados.", gallery_items

    except Exception as e:
        return f"❌ Error: {e}", []


# ═══════════════════════════════════════════════════════════════
# RESTO DE HANDLERS (sin cambios vs v5)
# ═══════════════════════════════════════════════════════════════

def ui_refresh_tpl():
    opts = listar_plantillas()
    choices = [(n, s) for (n, s) in opts]
    val = _CUR_TPL if _CUR_TPL else (choices[0][1] if choices else None)
    return (choices, val)

def ui_crear_plantilla(nombre, estilo="got_talent"):
    if not nombre or not nombre.strip():
        return "❌ Escribe un nombre."
    base = crear_plantilla(nombre.strip())
    meta = cargar_plantilla(os.path.basename(base))
    meta["estilo"] = estilo if estilo in ("got_talent", "la_voz") else "got_talent"
    guardar_plantilla(meta)
    if meta["estilo"] == "la_voz":
        for j in range(1,5):
            for estado in ("antes", "girando", "girado"):
                os.makedirs(os.path.join(base, "video", "reacciones_lavoz", f"juez_{j}", estado), exist_ok=True)
    return f"✅ Plantilla creada: {os.path.basename(base)} ({meta['estilo']})", ui_refresh_tpl()

def ui_subir_assets_juez_independiente(tpl_slug, j1_img, j1_audios, j2_img, j2_audios,
                                        j3_img, j3_audios, j4_img, j4_audios,
                                        esc_cercano, escs_lejanos, reac1, reac2,
                                        lv_j1_a, lv_j1_g, lv_j1_d, lv_j2_a, lv_j2_g, lv_j2_d,
                                        lv_j3_a, lv_j3_g, lv_j3_d, lv_j4_a, lv_j4_g, lv_j4_d, esc_closeup=None):
    if not tpl_slug:
        return "❌ Selecciona plantilla."
    try:
        tpl = cargar_plantilla(tpl_slug)
        base = tpl["_base_dir"]
        resultados = []
        img_dir = os.path.join(base, PLANTILLA_SUBDIRS["jueces_imagenes"])
        voz_dir = os.path.join(base, PLANTILLA_SUBDIRS["voces_jueces"])
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(voz_dir, exist_ok=True)
        for j_num, img_f, aud_fs in [(1,j1_img,j1_audios),(2,j2_img,j2_audios),
                                      (3,j3_img,j3_audios),(4,j4_img,j4_audios)]:
            if img_f is not None:
                src = img_f if isinstance(img_f, str) else getattr(img_f, "name", "")
                if src and os.path.exists(src):
                    shutil.copyfile(src, os.path.join(img_dir, f"juez_{j_num}.png"))
                    resultados.append(f"Juez {j_num}: imagen ✅")
            if aud_fs is not None:
                if not isinstance(aud_fs, list): aud_fs = [aud_fs]
                wavs = []
                for af in aud_fs:
                    if af is None: continue
                    src = af if isinstance(af, str) else getattr(af, "name", "")
                    if src and os.path.exists(src):
                        tmp = os.path.join(voz_dir, f"j{j_num}_tmp_{len(wavs)}.wav")
                        ffmpeg_to_wav_mono_24k(src, tmp)
                        wavs.append(tmp)
                if wavs:
                    dst = os.path.join(voz_dir, f"juez_{j_num}.wav")
                    if len(wavs) == 1:
                        shutil.copyfile(wavs[0], dst)
                    else:
                        cl = os.path.join(voz_dir, f"j{j_num}_c.txt")
                        with open(cl, "w") as f:
                            for w in wavs: f.write(f"file '{os.path.abspath(w)}'\n")
                        subprocess.run(
                            f"ffmpeg -y -f concat -safe 0 -i '{cl}' "
                            f"-ac 1 -ar 24000 -acodec pcm_s16le '{dst}'",
                            shell=True, capture_output=True)
                        try: os.remove(cl)
                        except: pass
                    for w in wavs:
                        try:
                            if w != dst and os.path.exists(w): os.remove(w)
                        except: pass
                    # Invalidar transcripción anterior del juez (si existe)
                    txt_old = os.path.join(JUECES_REF_DIR, f"juez_{j_num}_ref.txt")
                    if os.path.exists(txt_old):
                        try: os.remove(txt_old)
                        except: pass
                    resultados.append(f"Juez {j_num}: {len(wavs)} audio(s) ✅ (transcripción pendiente)")
        cdir = os.path.join(base, PLANTILLA_SUBDIRS["escenario_cercano"])
        os.makedirs(cdir, exist_ok=True)
        if esc_cercano:
            src = esc_cercano if isinstance(esc_cercano, str) else esc_cercano.name
            if src and os.path.exists(src):
                shutil.copyfile(src, os.path.join(cdir, "plantilla_plano_cercano.png"))
                resultados.append("Escenario cercano ✅")
        if esc_closeup:
            src = esc_closeup if isinstance(esc_closeup, str) else esc_closeup.name
            if src and os.path.exists(src):
                shutil.copyfile(src, os.path.join(cdir, PLANTILLA_CLOSEUP_FILE))
                resultados.append("Plantilla close-up (D) ✅")
        fdir = os.path.join(base, PLANTILLA_SUBDIRS["escenario_lejano"])
        os.makedirs(fdir, exist_ok=True)
        if escs_lejanos:
            if not isinstance(escs_lejanos, list): escs_lejanos = [escs_lejanos]
            for i, ef in enumerate(escs_lejanos, 1):
                if ef and i <= 3:
                    src = ef if isinstance(ef, str) else getattr(ef, "name", "")
                    if src and os.path.exists(src):
                        shutil.copyfile(src, os.path.join(fdir, f"plantilla_plano_lejano_{i}.png"))
            resultados.append("Escenarios lejanos ✅")
        r1d = os.path.join(base, PLANTILLA_SUBDIRS["reacciones_primera_mitad"])
        r2d = os.path.join(base, PLANTILLA_SUBDIRS["reacciones_segunda_mitad"])
        os.makedirs(r1d, exist_ok=True); os.makedirs(r2d, exist_ok=True)
        for rf_list, rd in [(reac1, r1d), (reac2, r2d)]:
            if rf_list:
                if not isinstance(rf_list, list): rf_list = [rf_list]
                for rf in rf_list:
                    if rf is None: continue
                    src = rf if isinstance(rf, str) else getattr(rf, "name", "")
                    if src and os.path.exists(src):
                        shutil.copyfile(src, os.path.join(rd, os.path.basename(src)))
        # Reacciones específicas La Voz: juez X / antes, girando, girado.
        for j, estado, lista in [
            (1,"antes",lv_j1_a),(1,"girando",lv_j1_g),(1,"girado",lv_j1_d),
            (2,"antes",lv_j2_a),(2,"girando",lv_j2_g),(2,"girado",lv_j2_d),
            (3,"antes",lv_j3_a),(3,"girando",lv_j3_g),(3,"girado",lv_j3_d),
            (4,"antes",lv_j4_a),(4,"girando",lv_j4_g),(4,"girado",lv_j4_d)]:
            rd = os.path.join(base, "video", "reacciones_lavoz", f"juez_{j}", estado)
            os.makedirs(rd, exist_ok=True)
            if lista:
                if not isinstance(lista, list): lista = [lista]
                for rf in lista:
                    if rf is None: continue
                    src = rf if isinstance(rf, str) else getattr(rf, "name", "")
                    if src and os.path.exists(src):
                        shutil.copyfile(src, os.path.join(rd, os.path.basename(src)))
        meta = cargar_plantilla(tpl_slug)
        meta["planos_lejanos_disponibles"] = sum(
            1 for i in [1,2,3] if os.path.exists(
                os.path.join(base, PLANTILLA_SUBDIRS["escenario_lejano"], f"plantilla_plano_lejano_{i}.png")))
        guardar_plantilla(meta)
        return "✅ Assets guardados:\n" + "\n".join(resultados)
    except Exception as e:
        return f"❌ Error: {e}"

def ui_nuevo_video(tpl_slug, personaje):
    if not tpl_slug:
        return "❌ Selecciona plantilla.", "", SKIP
    try:
        vp = create_new_video_project(tpl_slug, personaje)
        vp.estado["plantilla_slug"] = tpl_slug
        vp.estado["personaje"] = personaje
        vp.estado["creado_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        vp.save()
        _set_vp(vp.video_dir, tpl_slug)
        return f"✅ Video activo: {os.path.basename(vp.video_dir)}", vp.video_dir, ui_refresh_tpl()
    except Exception as e:
        return f"❌ Error: {e}", ""


def ui_descargar_ltx(preset_label: str):
    global _LTX_PATHS, _LTX_ENGINE
    try:
        if globals().get("LTX_ENGINE") == "2.5":      # motor LTX-2.5 (notebooks): descarga/prepara el suyo y deja _LTX_PATHS listo
            _LTX_PATHS = ltx25nb_paths()
            return ltx25nb_status_text()
        if not preset_label or preset_label not in LTX23_PRESETS:
            return f"❌ Preset inválido: '{preset_label}'"

        log(f"[UI] Descargando modelos LTX — preset: {preset_label}")
        paths = ensure_ltx23_models(preset_label)

        if not paths or not isinstance(paths, dict):
            return "❌ ensure_ltx23_models() no devolvió rutas válidas."

        _LTX_PATHS = paths

        # Motor LTX ahora es Wan2GP (Celda 13 nueva). No crear SDLTXVideo23.
        # Verificar que el backend esté disponible:
        try:
            backend = get_ltx_backend()
            if not backend.is_available():
                log("[UI] ⚠ Backend LTX-2.5 no disponible. Verifica Celda 13.")
        except Exception:
            log("[UI] ⚠ Backend LTX-2.5 no disponible. Verifica Celda 13.")

        p = _LTX_PATHS
        lineas = [
            f"✅ LTX-{globals().get('LTX_VERSION', '2.5')} listo:",
            f"  Preset:      {p.get('_preset', preset_label)}",
            f"  Transformer: {os.path.basename(p.get('transformer', '?'))}",
            f"  Encoder:     {os.path.basename(p.get('encoder', '?'))}",
            f"  Video VAE:   {os.path.basename(p.get('video_vae', '?'))}",
            f"  Audio VAE:   {os.path.basename(p.get('audio_vae', '?'))}",
            f"  Embeddings:  {os.path.basename(p.get('embeddings_connector', '?'))}",
            f"  VRAM est.:   {p.get('_vram_estimado', 0):.0f} GB",
            f"  Steps:       {p.get('_steps', 8)} | CFG: {p.get('_cfg', 1.0)}",
            f"  /tmp libre:  {free_gb('/kaggle/tmp'):.1f} GB",
        ]
        return "\n".join(lineas)

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        log(f"[UI] Error en ui_descargar_ltx:\n{tb}")
        return f"❌ Error: {e}"

def ui_regenerar_imagen(tpl, personaje, p_reemplazar, img_key, seed_v):
    try:
        vp = _get_vp(); tpl = tpl or _CUR_TPL
        params = vp.params.get("etapa1", {})
        paths = etapa1_generar_imagenes(
            vp, tpl, personaje, p_reemplazar,
            edad=int(params.get("edad", 28)),
            vestuario=params.get("vestuario", "vestido elegante de gala"),
            planos_lejanos_a_usar=int(params.get("planos_lejanos_a_usar", 3)),
            diffusion_quant=params.get("diffusion_quant","Q4_K"),
            encoder_quant=params.get("encoder_quant","Q4_K_M"),
            mmproj_quant=params.get("mmproj_quant","Q8_0"),
            steps_A=int(params.get("steps_A",18)),
            steps_edit=int(params.get("steps_edit",18)),
            cfg=float(params.get("cfg",6.0)), seed=int(seed_v),
            prompt_A_custom=_e1_prompt_a_custom())
        out = paths.get(img_key)
        return f"✅ {img_key} regenerada.", out if out and os.path.exists(out) else None
    except Exception as e:
        return f"❌ Error: {e}", None

def ui_subir_cancion(song_file):
    if not song_file: return "❌ No se subió audio."
    try:
        vp = _get_vp()
        src = song_file if isinstance(song_file, str) else song_file.name
        out = os.path.join(vp.video_dir, "etapa3_cancion", "song.wav")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        ffmpeg_to_wav_mono_24k(src, out)
        vp.estado.setdefault("etapa3", {})["song_wav"] = out
        vp.save()
        dur = _ffprobe_duration(out) or 0
        return f"✅ Canción lista: {out} ({dur:.1f}s)"
    except Exception as e:
        return f"❌ Error: {e}"

def ui_regen_5s(tpl, personaje, clip_path, seed_v):
    try:
        vp = _get_vp(); tpl = tpl or _CUR_TPL
        if not _LTX_PATHS: return "❌ Descarga LTX.", None
        new = etapa3_regenerar_clip_5s(vp, clip_path, personaje, _LTX_PATHS, seed=int(seed_v))
        return "✅ Clip 5s regenerado.", new
    except Exception as e: return f"❌ Error: {e}", None

def ui_build_tl(tpl, personaje, intro_seconds=30):
    try:
        tpl = tpl or _CUR_TPL
        result, html = ui_build_timeline(tpl, personaje, intro_seconds)
        return result, html
    except Exception as e:
        return f"❌ Error: {e}", ""

def ui_renderizar_cancion(tpl, personaje):
    try:
        vp = _get_vp(); tpl = tpl or _CUR_TPL
        if not _LTX_PATHS: return "❌ Descarga LTX.", None
        out = etapa3_paso3_renderizar_secuencia(vp, tpl, personaje, _LTX_PATHS)
        return f"✅ Canción renderizada: {os.path.basename(out)}", out
    except Exception as e:
        return f"❌ Error: {e}", None

def ui_regen_5s(tpl, personaje, clip_path, seed_v):
    try:
        vp = _get_vp(); tpl = tpl or _CUR_TPL
        if not _LTX_PATHS: return "❌ Descarga LTX.", None
        new = etapa3_regenerar_clip_5s(vp, clip_path, personaje, _LTX_PATHS, seed=int(seed_v))
        return "✅ Clip 5s regenerado.", new
    except Exception as e:
        return f"❌ Error: {e}", None

import threading
_GPU_LOCK = threading.Lock()      # v7: evita lanzar dos tareas de GPU a la vez (LTX/Qwen)
_BUSY_MSG = "⏳ Hay otra tarea de GPU en curso (generación o regeneración). Espera a que termine."

def _ui_run_etapa(etapa, tpl, personaje, historia, model_id, fast_mode_tts, modo, solo_preview=False):
    # modo: "nuevo" → guion NUEVO (xKiro) | "actual" → usa el guion guardado/editado |
    #       "auto"  → reutiliza el guion si existe, si no lo genera
    # solo_preview=True → TTS + video SOLO con imágenes (no usa LTX ni lipsync)
    if not _GPU_LOCK.acquire(blocking=False):
        return _BUSY_MSG, None
    try:
        vp = _get_vp(); tpl = tpl or _CUR_TPL
        if not _LTX_PATHS and not solo_preview:
            return "❌ Descarga LTX.", None
        out = ejecutar_etapa_dialogos(
            vp, tpl, personaje, etapa, _LTX_PATHS or {},
            historia_base=historia or "", model_id=model_id,
            fast_mode_tts=bool(fast_mode_tts),
            regenerar_guion=(modo == "nuevo"),
            usar_guion_actual=(modo == "actual"),
            solo_preview=bool(solo_preview),
        )
        origen = {"nuevo": "guion NUEVO", "actual": "guion ACTUAL"}.get(modo, "guion existente o nuevo")
        if solo_preview:
            return (f"✅ {etapa.capitalize()} PREVIEW listo ({origen}): audio + imágenes, sin lipsync.\n"
                    f"Escúchalo; si el guion suena bien pulsa «🎬 Continuar con lipsync».", out)
        return f"✅ {etapa.capitalize()} completada ({origen}).", out
    except Exception as e:
        import traceback
        log(f"[UI {etapa}] ❌ {e}\n{traceback.format_exc()[-1500:]}")
        return f"❌ Error: {e}", None
    finally:
        _GPU_LOCK.release()

def ui_etapa2(tpl, personaje, historia, model_id, fast_mode_tts):
    return _ui_run_etapa("etapa2", tpl, personaje, historia, model_id, fast_mode_tts, "nuevo")

def ui_etapa2_guion_actual(tpl, personaje, historia, model_id, fast_mode_tts):
    return _ui_run_etapa("etapa2", tpl, personaje, historia, model_id, fast_mode_tts, "actual")

def ui_etapa4(tpl, personaje, model_id, fast_mode_tts):
    return _ui_run_etapa("etapa4", tpl, personaje, "", model_id, fast_mode_tts, "nuevo")

def ui_etapa4_guion_actual(tpl, personaje, model_id, fast_mode_tts):
    return _ui_run_etapa("etapa4", tpl, personaje, "", model_id, fast_mode_tts, "actual")

def ui_generar_solo_guion(etapa, tpl, personaje, historia, model_id):
    # Genera el guion (sin TTS ni video) y lo deja cargado en el editor.
    try:
        vp = _get_vp()
        data = generar_guion_con_respaldo(vp, personaje, etapa,
                                          historia_base=historia or "", model_id=model_id)
        n = len(data.get("fragmentos", []))
        dur = _fnum(data.get("duracion_total_estimada_min"))
        msg = (f"✅ Guion {etapa} generado y guardado: {n} fragmentos (~{dur:.1f} min).\n"
               f"Revísalo/edítalo en '✏️ EDITAR GUION MANUALMENTE' y luego pulsa "
               f"'⏯️ Generar con guion actual'.")
        return msg, json.dumps(data, ensure_ascii=False, indent=2), etapa
    except Exception as e:
        import traceback
        log(f"[UI guion {etapa}] ❌ {e}\n{traceback.format_exc()[-1200:]}")
        return f"❌ Error generando guion: {e}", "", SKIP

def ui_regen_frag(tpl, personaje, etapa_sel, frag_idx, nuevo_texto):
    try:
        vp = _get_vp(); tpl = tpl or _CUR_TPL
        if not _LTX_PATHS: return "❌ Descarga LTX."
        return regenerar_fragmento_dialogo(
            vp, tpl, personaje, etapa_sel,
            int(frag_idx), nuevo_texto=nuevo_texto,
            ltx_paths=_LTX_PATHS,
        )
    except Exception as e:
        return f"❌ Error: {e}"

def ui_render_final(tpl, etapa2_on, etapa4_on):
    try:
        vp = _get_vp()
        out = render_video_final(vp, {"etapa2": bool(etapa2_on), "etapa3": True, "etapa4": bool(etapa4_on)})
        return f"✅ Video final: {os.path.basename(out)}", out
    except Exception as e:
        return f"❌ Error: {e}", None

def ui_publicar_dataset():
    try: return publicar_modelos_como_dataset()
    except Exception as e: return f"❌ Error: {e}"

def ui_ver_estado():
    try:
        vp = _get_vp()
        voice_st = load_contestant_voice_state()
        lineas = [
            f"Video: {os.path.basename(vp.video_dir)}",
            f"Aprobados: {vp.estado.get('aprobados',{})}",
            f"Timeline: {len(vp.timeline_items)} clips",
            f"",
            f"🎙️ Voz concursante: {voice_st.get('mode') or 'no config'} | validada={voice_st.get('validated',False)}",
            f"   Ref: {os.path.basename(voice_st.get('ref_wav_path','')) or 'ninguna'}",
        ]
        for et in ["etapa2", "etapa3", "etapa4"]:
            lineas.append(f"{et}: {vp.estado.get(et,{}).get('video_final','(sin video)')}")
        lineas.append(f"FINAL: {vp.estado.get('video_final','(sin render)')}")
        lineas.append(f"/working: {free_gb('/kaggle/working'):.2f} GB | /tmp: {free_gb('/kaggle/tmp'):.2f} GB")
        return "\n".join(lineas)
    except Exception as e:
        return f"Error: {e}"

def ui_ver_guion_json():
    try:
        vp = _get_vp()
        g2 = vp.estado.get("etapa2", {}).get("guion_json", {})
        g4 = vp.estado.get("etapa4", {}).get("guion_json", {})
        return (json.dumps(g2, ensure_ascii=False, indent=2) +
                "\n\n--- ETAPA 4 ---\n\n" +
                json.dumps(g4, ensure_ascii=False, indent=2))
    except Exception as e:
        return str(e)

# ── Helpers de reanudación ───────────────────────────────────

def _video_mtime(p):
    try:
        for fn in ["estado.json","timeline.json"]:
            fp = os.path.join(p, fn)
            if os.path.exists(fp): return os.path.getmtime(fp)
        return os.path.getmtime(p)
    except: return time.time()

def _list_video_dirs():
    if not os.path.isdir(VIDEOS_DIR): return []
    dirs = []
    for name in os.listdir(VIDEOS_DIR):
        p = os.path.join(VIDEOS_DIR, name)
        if os.path.isdir(p) and (os.path.exists(os.path.join(p,"estado.json")) or
                                  os.path.exists(os.path.join(p,"timeline.json"))):
            dirs.append(p)
    dirs.sort(key=_video_mtime, reverse=True)
    return dirs

def _video_label(p):
    try: mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(_video_mtime(p)))
    except: mtime = "?"
    return f"{os.path.basename(p)} · {mtime}"

def _gallery_images(vp_dir):
    img_dir = os.path.join(vp_dir, "etapa1_imagenes")
    keys = [("A","concursante_base.png"),("B","concursante_cuerpo_completo.png"),
            ("C","concursante_plano_cercano.png"),("D","concursante_closeup.png"),
            ("E","concursante_plano_lejano_1.png"),("F","concursante_plano_lejano_2.png"),
            ("G","concursante_plano_lejano_3.png")]
    return [(os.path.join(img_dir,fn),lb) for lb,fn in keys
            if os.path.exists(os.path.join(img_dir,fn))]

def _safe_dur(path):
    try:
        d = _ffprobe_duration(path)
        return f"{d:.1f}s" if d else "?"
    except: return "?"

def _progress_text(vp_dir):
    if not vp_dir or not os.path.isdir(vp_dir): return "No hay video activo."
    try: vp = VideoProject(vp_dir)
    except Exception as e: return f"Error: {e}"
    imgs = _gallery_images(vp_dir)
    labels = [x[1] for x in imgs]
    _h3p = e1_usa_h3()
    missing = [k for k in ["A","B","C","D","E","F","G"] if k not in labels and not (_h3p and k == "B")]
    e2 = vp.estado.get("etapa2",{}) or {}
    g2 = (e2.get("guion_json",{}) or {}).get("fragmentos",[]) or []
    e3 = vp.estado.get("etapa3",{}) or {}
    song = e3.get("song_wav","")
    song_ok = bool(song and os.path.exists(song))
    clips5 = [c for c in (e3.get("clips_5s",[]) or []) if os.path.exists(c)]
    e4 = vp.estado.get("etapa4",{}) or {}
    g4 = (e4.get("guion_json",{}) or {}).get("fragmentos",[]) or []
    fv = vp.estado.get("video_final","")
    # Voz del concursante
    voice_st = load_contestant_voice_state()
    voz_ok = voice_st.get("validated", False)
    voz_info = f"{'✅' if voz_ok else '❌'} {voice_st.get('mode') or 'no configurada'}"
    L = [
        f"📂 {os.path.basename(vp_dir)}",
        f"🎭 {vp.estado.get('personaje','?')} | 📁 {vp.estado.get('plantilla_slug',_CUR_TPL or '?')}",
        f"🎙️ Voz concursante: {voz_info}",
        "",
        f"🖼️ E1: {len([l for l in labels if not (_h3p and l == 'B')])}/{6 if _h3p else 7} | Faltan: {', '.join(missing) if missing else 'ninguna'}",
        f"🎙️ E2: {'✅' if g2 else '❌'} ({len(g2)} frags) | 🎵 E3: canción {'✅' if song_ok else '❌'} | clips5s: {len(clips5)}",
        f"🏆 E4: {'✅' if g4 else '❌'} ({len(g4)} frags) | 🎞️ FINAL: {'✅ '+os.path.basename(fv) if fv and os.path.exists(fv) else '❌'}",
    ]
    try:
        L.append(f"💾 /working: {free_gb('/kaggle/working'):.2f} GB | /tmp: {free_gb('/kaggle/tmp'):.2f} GB")
    except: pass
    return "\n".join(L)

def ui_listar_videos():
    dirs = _list_video_dirs()
    choices = [(_video_label(p),p) for p in dirs]
    val = _CUR_VP_DIR if _CUR_VP_DIR and os.path.isdir(_CUR_VP_DIR) else (dirs[0] if dirs else None)
    if val and all(c[1]!=val for c in choices):
        choices.insert(0, (_video_label(val), val))
    return (choices, val)

def ui_scan_ultimo_video():
    global _CUR_VP_DIR, _CUR_TPL
    dirs = _list_video_dirs()
    choices = [(_video_label(p),p) for p in dirs]
    sel = _CUR_VP_DIR if _CUR_VP_DIR and os.path.isdir(_CUR_VP_DIR) else (dirs[0] if dirs else None)
    if sel and all(c[1]!=sel for c in choices):
        choices.insert(0, (_video_label(sel), sel))
    if sel:
        try:
            vp = VideoProject(sel)
            tpl = vp.estado.get("plantilla_slug") or _CUR_TPL
            if tpl: _CUR_TPL = tpl
        except: pass
        _set_vp(sel, _CUR_TPL or "")
        return _progress_text(sel), _gallery_images(sel), sel, sel, choices
    return "No hay videos.\n1) Crea plantilla.\n2) Crea video.", [], None, "", choices

def ui_cargar_video_seleccionado(video_path):
    global _CUR_VP_DIR, _CUR_TPL
    if not video_path or not os.path.isdir(video_path):
        return "❌ Video no existe.", [], "Ninguno", ""
    try:
        vp = VideoProject(video_path)
        tpl = vp.estado.get("plantilla_slug") or _CUR_TPL
        if tpl: _CUR_TPL = tpl
    except: pass
    _set_vp(video_path, _CUR_TPL or "")
    return _progress_text(video_path), _gallery_images(video_path), os.path.basename(video_path), video_path

def ui_refrescar_progreso():
    if _CUR_VP_DIR and os.path.isdir(_CUR_VP_DIR):
        return _progress_text(_CUR_VP_DIR), _gallery_images(_CUR_VP_DIR)
    return "No hay video activo.", []

def ui_initial_load():
    prog, gal, sel, ruta, ch = ui_scan_ultimo_video()
    return prog, gal, sel, ruta, ch, ui_refresh_tpl()


def ui_guardar_guion_editado(etapa_sel, guion_texto):
    try:
        vp = _get_vp()
        return guardar_guion_editado(vp, etapa_sel, guion_texto)
    except Exception as e:
        return f"❌ Error: {e}"

# ═══════════════════════════════════════════════════════════════
# v7 — NUEVOS HANDLERS: preview con imágenes · timeline por fragmento ·
#      regenerar clip lipsync · automatización por etapas · diagnóstico LTX
# ═══════════════════════════════════════════════════════════════
def _bump(n):
    try:
        return int(n) + 1
    except Exception:
        return 1

def _bump3(a, b, c):
    return _bump(a), _bump(b), _bump(c)

# ── Preview con imágenes (Etapas 2 y 4) ──────────────────────
def ui_etapa2_preview(tpl, personaje, historia, model_id, fast_mode_tts):
    return _ui_run_etapa("etapa2", tpl, personaje, historia, model_id, fast_mode_tts,
                         "auto", solo_preview=True)

def ui_etapa4_preview(tpl, personaje, model_id, fast_mode_tts):
    return _ui_run_etapa("etapa4", tpl, personaje, "", model_id, fast_mode_tts,
                         "auto", solo_preview=True)

def ui_probar_entorno_ltx():
    try:
        if globals().get("LTX_ENGINE") == "2.5":
            return ltx25nb_diag()
        if globals().get("LTX_VERSION") == "2.3":
            return ltx23_diag()
        pp = ensure_ltx_env(force=True)
        msg = "✅ Entorno LTX-2.5 OK: el subproceso puede importar transformers + mmgp."
        if pp:
            msg += f"\n   Se usa un huggingface_hub compatible aislado en: {pp}"
        return msg
    except Exception as e:
        return f"❌ {e}"

# ── Filas del timeline por fragmentos ────────────────────────
_ESTADO_DIALOGO = {
    "lipsync":   "🎬 Lipsync LTX ✅",
    "fallback":  "⚠️ Lipsync FALLÓ → clip estático",
    "preview":   "🖼️ Preview (imagen + audio)",
    "audio":     "🔊 Solo audio",
    "pendiente": "⏳ Pendiente",
}

def ui_filas_timeline_dialogo(etapa):
    try:
        vp = _get_vp()
    except Exception:
        return {"msg": "Crea o carga un video para ver el timeline.", "rows": []}
    try:
        filas = estado_fragmentos_dialogo(vp, etapa)
    except Exception as e:
        return {"msg": f"❌ No se pudo leer el timeline: {e}", "rows": []}
    if not filas:
        return {"msg": "Aún no hay guion en esta etapa. Pulsa «📝 Generar solo guion».", "rows": []}
    cuenta = {}
    for f in filas:
        cuenta[f["estado"]] = cuenta.get(f["estado"], 0) + 1
    resumen = " · ".join(f"{_ESTADO_DIALOGO.get(k, k)}: **{v}**" for k, v in cuenta.items())
    rows = []
    for f in filas:
        txt = f["texto"].replace("\n", " ")
        if len(txt) > 170:
            txt = txt[:170] + "…"
        dur = f"{f['dur']:.1f}s" if f.get("dur") else "—"
        extra = " · ✏️ el texto cambió: audio desactualizado" if f["desactualizado"] else ""
        md = (f"**#{f['idx']:02d} · {f['hablante']}** · ⏱ {dur} · "
              f"{_ESTADO_DIALOGO.get(f['estado'], f['estado'])}{extra}\n\n«{txt}»")
        video = f["clip"] or f["preview"] or ""
        rows.append({"idx": f["idx"], "md": md, "video": video,
                     "audio": (f["audio"] if not video else "")})
    return {"msg": f"{len(filas)} fragmentos — {resumen}", "rows": rows}

_TIPO_CLIP = {"reaccion": "😮 reacción", "plano_lejano_5s": "🎥 plano lejano 5s",
              "lipsync_15s": "🎤 lipsync", "dialogo": "💬 diálogo"}
_ESTADO_CLIP = {"pendiente": "⏳ pendiente", "completado": "✅ listo",
                "completado_fallback": "⚠️ lipsync FALLÓ → imagen estática"}

def ui_filas_timeline_cancion():
    try:
        vp = _get_vp()
    except Exception:
        return {"msg": "Crea o carga un video para ver el timeline.", "rows": []}
    try:
        filas = etapa3_filas_timeline(vp)
    except Exception as e:
        return {"msg": f"❌ No se pudo leer el timeline: {e}", "rows": []}
    if not filas:
        return {"msg": "Aún no hay timeline. Pulsa «📊 Construir timeline».", "rows": []}
    n_lip = sum(1 for f in filas if f["tipo"] == "lipsync_15s")
    n_ok = sum(1 for f in filas if f["tipo"] == "lipsync_15s" and f["estado"] == "completado")
    rows = []
    for f in filas:
        es_lip = (f["tipo"] == "lipsync_15s")
        md = (f"**{f['clip_id']} · {_TIPO_CLIP.get(f['tipo'], f['tipo'])}** · "
              f"{f['start']:.1f}s → {f['end']:.1f}s ({f['dur']:.1f}s) · "
              f"{_ESTADO_CLIP.get(f['estado'], f['estado'])}")
        rows.append({"clip_id": f["clip_id"], "md": md, "video": f["video"], "lipsync": es_lip})
    return {"msg": f"{len(filas)} clips en el timeline — lipsync LTX listos: **{n_ok}/{n_lip}**. "
                   f"Los planos de 5s son compartidos: se regeneran en «Regenerar clip 5s específico».",
            "rows": rows}

# ── Regenerar un clip lipsync ────────────────────────────────
def ui_regen_clip_dialogo(etapa, idx, tpl, personaje):
    if not _GPU_LOCK.acquire(blocking=False):
        return _BUSY_MSG
    try:
        vp = _get_vp(); tpl = tpl or _CUR_TPL
        if not _LTX_PATHS:
            return "❌ Descarga LTX."
        return regenerar_clip_lipsync_fragmento(vp, tpl, personaje, etapa, int(idx), _LTX_PATHS)
    except Exception as e:
        import traceback
        log(f"[UI regen lipsync {etapa} #{idx}] ❌ {e}\n{traceback.format_exc()[-1200:]}")
        return f"❌ Error: {e}"
    finally:
        _GPU_LOCK.release()

def ui_regen_clip_cancion(clip_id, tpl, personaje):
    if not _GPU_LOCK.acquire(blocking=False):
        return _BUSY_MSG
    try:
        vp = _get_vp(); tpl = tpl or _CUR_TPL
        if not _LTX_PATHS:
            return "❌ Descarga LTX."
        out, reens = etapa3_regenerar_clip_lipsync(vp, tpl, personaje, clip_id, _LTX_PATHS)
        extra = ("🎞️ Canción reensamblada." if reens else
                 "ℹ️ Aún faltan lipsync por renderizar: pulsa «▶️ Renderizar Etapa 3» para ensamblar.")
        return f"✅ Lipsync {clip_id} regenerado.\n{extra}"
    except Exception as e:
        import traceback
        log(f"[UI regen lipsync canción {clip_id}] ❌ {e}\n{traceback.format_exc()[-1200:]}")
        return f"❌ Error: {e}"
    finally:
        _GPU_LOCK.release()

def _mk_regen_dialogo(etapa, idx):
    def _fn(tpl, personaje):
        return ui_regen_clip_dialogo(etapa, idx, tpl, personaje)
    return _fn

def _mk_regen_cancion(clip_id):
    def _fn(tpl, personaje):
        return ui_regen_clip_cancion(clip_id, tpl, personaje)
    return _fn


# ═══════════════════════════════════════════════════════════════
# v8 — CLIPS 5s LEJANOS: ver · regenerar · subir desde el PC
#   (código NUEVO y aislado: no modifica ninguna función existente)
#   - Lista TODOS los far_*.mp4 de planos_5s con su video.
#   - Regenerar: genera en un archivo temporal FUERA de planos_5s y solo si
#     sale bien reemplaza el clip (si LTX falla se conserva el anterior).
#   - Subir: normaliza el clip del PC (1152x704, 24 fps, sin audio, 5.0 s)
#     para que el render lo trate igual que uno generado por LTX.
# ═══════════════════════════════════════════════════════════════
import tempfile as _tf5

_CLIP5_W, _CLIP5_H, _CLIP5_FPS, _CLIP5_DUR = 1152, 704, 24, 5.0

def _clips5s_dir(vp):
    d = os.path.join(vp.video_dir, "etapa3_cancion", "planos_5s")
    os.makedirs(d, exist_ok=True)
    return d

def _clip5s_key(path):
    """'far_E_v1.mp4' → 'E' (None si el nombre no sigue el patrón far_<E|F|G>_...)."""
    m = re.match(r"far_([EFG])_", os.path.basename(path), re.I)
    return m.group(1).upper() if m else None

def _clip5s_normalizar(src, dst):
    """Convierte un video del PC al formato de los clips LTX y lo deja en dst (atómico)."""
    import subprocess as _sp5
    tmpd = _tf5.mkdtemp(prefix="clip5s_")
    try:
        tmp = os.path.join(tmpd, "norm.mp4")
        vf = (f"scale={_CLIP5_W}:{_CLIP5_H}:force_original_aspect_ratio=increase,"
              f"crop={_CLIP5_W}:{_CLIP5_H},setsar=1,fps={_CLIP5_FPS},"
              f"tpad=stop_mode=clone:stop_duration={_CLIP5_DUR:.3f}")
        r = _sp5.run(["ffmpeg", "-y", "-i", src, "-an", "-vf", vf,
                      "-t", f"{_CLIP5_DUR:.6f}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                      "-crf", "18", "-preset", "fast", tmp],
                     capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) < 10000:
            raise RuntimeError("FFmpeg no pudo convertir el clip:\n" + (r.stderr or "")[-800:])
        d = _ffprobe_duration(tmp) or 0.0
        if d < _CLIP5_DUR - 0.2:
            raise RuntimeError(f"El clip convertido dura {d:.2f}s (se esperaban {_CLIP5_DUR}s).")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(tmp, dst)
        return dst
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)

def _clip5s_borrar_preview(clip_path):
    p = clip_path.replace(".mp4", "_preview.png")
    if os.path.exists(p):
        try: os.remove(p)
        except Exception: pass

def ui_filas_clips5s():
    try:
        vp = _get_vp()
    except Exception:
        return {"msg": "Crea o carga un video para ver los clips 5s.", "rows": []}
    try:
        d = os.path.join(vp.video_dir, "etapa3_cancion", "planos_5s")
        files = (sorted(f for f in os.listdir(d) if f.lower().endswith(".mp4"))
                 if os.path.isdir(d) else [])
        rows = []
        for f in files:
            p = os.path.join(d, f)
            dur = _ffprobe_duration(p) or 0.0
            kb = os.path.getsize(p) // 1024
            rows.append({"path": p, "key": _clip5s_key(p),
                         "md": f"**{f}** · {dur:.1f}s · {kb} KB"})
        if not rows:
            return {"msg": "Aún no hay clips 5s. Genéralos arriba o sube los tuyos aquí abajo.", "rows": []}
        return {"msg": f"{len(rows)} clips 5s lejanos. Regenerar o reemplazar un clip conserva su nombre, "
                       f"así que el timeline ya construido lo usa automáticamente. "
                       f"Un clip NUEVO (subido) entra en el próximo «📊 Construir timeline».",
                "rows": rows}
    except Exception as e:
        return {"msg": f"❌ No se pudo leer planos_5s: {e}", "rows": []}

def ui_regen_clip5s_fila(clip_path, personaje, seed_v):
    if not _GPU_LOCK.acquire(blocking=False):
        return _BUSY_MSG
    try:
        vp = _get_vp()
        if not _LTX_PATHS:
            return "❌ Descarga LTX."
        key = _clip5s_key(clip_path)
        if not key:
            return ("❌ Este clip no viene de una imagen E/F/G (nombre sin patrón far_<E|F|G>_...). "
                    "Reemplázalo subiendo otro clip.")
        idx = {"E": 1, "F": 2, "G": 3}[key]
        img_path = os.path.join(vp.video_dir, "etapa1_imagenes", f"concursante_plano_lejano_{idx}.png")
        if not os.path.exists(img_path):
            return f"❌ La imagen base {key} no existe. Genera la Etapa 1 primero."
        try:
            seed = int(seed_v) if seed_v not in (None, "") else -1
        except Exception:
            seed = -1
        prompt_str, direccion = render_prompt_5s(personaje)
        tmpd = _tf5.mkdtemp(prefix="regen5s_")
        try:
            tmp = os.path.join(tmpd, os.path.basename(clip_path))
            generar_clip_5s(vp, img_path, prompt_str, tmp, _LTX_PATHS, seed=seed,
                            fps=_CLIP5_FPS, width=_CLIP5_W, height=_CLIP5_H)
            if not os.path.exists(tmp) or os.path.getsize(tmp) < 10000:
                raise RuntimeError("El clip regenerado no es válido; se conserva el anterior.")
            shutil.move(tmp, clip_path)
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)
        _clip5s_borrar_preview(clip_path)
        log(f"[5s REGEN UI] {os.path.basename(clip_path)} regenerado ({direccion})")
        return f"✅ {os.path.basename(clip_path)} regenerado ({direccion})."
    except Exception as e:
        import traceback
        log(f"[5s REGEN UI] ❌ {e}\n{traceback.format_exc()[-1000:]}")
        return f"❌ Error (se conserva el clip anterior): {e}"
    finally:
        _GPU_LOCK.release()

def ui_reemplazar_clip5s(clip_path, archivo):
    try:
        if not archivo:
            return "⚠️ Selecciona primero un video de tu PC."
        src = archivo if isinstance(archivo, str) else getattr(archivo, "name", str(archivo))
        _get_vp()
        _clip5s_normalizar(src, clip_path)
        _clip5s_borrar_preview(clip_path)
        log(f"[5s SUBIR UI] {os.path.basename(clip_path)} reemplazado por clip propio")
        return f"✅ {os.path.basename(clip_path)} reemplazado por tu clip (convertido a {_CLIP5_W}x{_CLIP5_H}, 5s)."
    except Exception as e:
        return f"❌ Error: {e}"

def ui_agregar_clip5s(key, archivo):
    try:
        if not archivo:
            return "⚠️ Selecciona primero un video de tu PC."
        if key not in ("E", "F", "G"):
            return "❌ Elige E, F o G."
        src = archivo if isinstance(archivo, str) else getattr(archivo, "name", str(archivo))
        vp = _get_vp()
        d = _clips5s_dir(vp)
        n = 1
        while os.path.exists(os.path.join(d, f"far_{key}_u{n}.mp4")):
            n += 1
        dst = os.path.join(d, f"far_{key}_u{n}.mp4")
        _clip5s_normalizar(src, dst)
        vp.estado.setdefault("etapa3", {}).setdefault("clips_5s", [])
        if dst not in vp.estado["etapa3"]["clips_5s"]:
            vp.estado["etapa3"]["clips_5s"].append(dst)
        vp.save()
        log(f"[5s SUBIR UI] clip propio añadido → {dst}")
        return (f"✅ Clip añadido: {os.path.basename(dst)}. "
                f"Pulsa «📊 Construir timeline» para que entre en la distribución.")
    except Exception as e:
        return f"❌ Error: {e}"

def _mk_regen_clip5s(clip_path):
    def _fn(personaje, seed_v):
        return ui_regen_clip5s_fila(clip_path, personaje, seed_v)
    return _fn

def _mk_reemplazar_clip5s(clip_path):
    def _fn(archivo):
        return ui_reemplazar_clip5s(clip_path, archivo)
    return _fn

# ── Generar un clip EXTRA (E+ / F+ / G+) con la misma imagen ──
def ui_gen_5s_extra(img_key, personaje, seed_v):
    """Genera un clip 5s ADICIONAL de la imagen E/F/G: usa el primer far_<K>_v<N>.mp4 libre
    (N desde 2). Nunca sobrescribe ni toca los clips existentes. Retorna (status, gallery)."""
    if not _GPU_LOCK.acquire(blocking=False):
        return _BUSY_MSG, []
    try:
        vp = _get_vp()
        if not _LTX_PATHS:
            return "❌ Descarga primero los modelos LTX.", []
        idx = {"E": 1, "F": 2, "G": 3}.get(img_key)
        if not idx:
            return f"❌ Key inválida: {img_key}", []
        img_path = os.path.join(vp.video_dir, "etapa1_imagenes", f"concursante_plano_lejano_{idx}.png")
        if not os.path.exists(img_path):
            return f"❌ Imagen {img_key} no existe. Genera Etapa 1 primero.", []
        try:
            seed = int(seed_v) if seed_v not in (None, "") else -1
        except Exception:
            seed = -1

        out_dir = _clips5s_dir(vp)
        n = 2
        while os.path.exists(os.path.join(out_dir, f"far_{img_key}_v{n}.mp4")):
            n += 1
        out_mp4 = os.path.join(out_dir, f"far_{img_key}_v{n}.mp4")

        prompt_str, direccion = render_prompt_5s(personaje)
        tmpd = _tf5.mkdtemp(prefix="extra5s_")
        try:
            tmp = os.path.join(tmpd, os.path.basename(out_mp4))
            generar_clip_5s(vp, img_path, prompt_str, tmp, _LTX_PATHS, seed=seed,
                            fps=_CLIP5_FPS, width=_CLIP5_W, height=_CLIP5_H)
            if not os.path.exists(tmp) or os.path.getsize(tmp) < 10000:
                raise RuntimeError("El clip generado no es válido; no se añadió nada.")
            shutil.move(tmp, out_mp4)
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)

        vp.estado.setdefault("etapa3", {}).setdefault("clips_5s", [])
        if out_mp4 not in vp.estado["etapa3"]["clips_5s"]:
            vp.estado["etapa3"]["clips_5s"].append(out_mp4)
        vp.save()
        log(f"[5s EXTRA] {img_key}+ generado → {out_mp4} ({direccion})")

        gallery_items = [(img_path, f"Ref {img_key}")]
        preview_png = out_mp4.replace(".mp4", "_preview.png")
        try:
            import subprocess as _sp5
            _sp5.run(["ffmpeg", "-y", "-i", out_mp4, "-vframes", "1", "-q:v", "2", preview_png],
                     capture_output=True, timeout=15)
        except Exception:
            pass
        if os.path.exists(preview_png):
            gallery_items.append((preview_png, f"{os.path.basename(out_mp4)} — {os.path.getsize(out_mp4)//1024}KB"))
        return (f"✅ Clip extra {img_key}+ generado ({direccion}) → {os.path.basename(out_mp4)}. "
                f"Pulsa «📊 Construir timeline» para que entre en la distribución."), gallery_items
    except Exception as e:
        import traceback
        log(f"[5s EXTRA] ❌ {e}\n{traceback.format_exc()[-1000:]}")
        return f"❌ Error: {e}", []
    finally:
        _GPU_LOCK.release()

def _make_gen5s_extra_fn(key):
    def _fn(personaje, seed_v):
        return ui_gen_5s_extra(key, personaje, seed_v)
    return _fn


# ── AUTOMATIZACIÓN por etapas ────────────────────────────────
_MODOS_DIALOGO = {
    "Completo (audio + lipsync LTX)": "completo",
    "Solo preview con imágenes (sin lipsync)": "preview",
}
_MODOS_GUION = {
    "Reutilizar guion si existe (si no, generar nuevo)": "auto",
    "Generar guion NUEVO": "nuevo",
    "Usar guion ACTUAL (editado)": "actual",
}

def ui_automatizar(tpl, personaje, historia, model_e2, model_e4, fast_e2, fast_e4,
                   inc_e2, inc_cancion, inc_e4, modo_dialogo_lbl, modo_guion_lbl,
                   reconstruir_tl, render_final):
    # Generador: va mostrando el progreso. Cada etapa es independiente: si una falla se anota
    # y se continúa con las demás. Orden: Etapa 2 → Canción → Etapa 4.
    if not (inc_e2 or inc_cancion or inc_e4):
        yield "❌ Marca al menos una etapa.", SKIP
        return
    if not _GPU_LOCK.acquire(blocking=False):
        yield _BUSY_MSG, SKIP
        return
    lines, last_video = [], None
    def _snap():
        return "\n".join(lines)
    try:
        vp = _get_vp(); tpl = tpl or _CUR_TPL
        modo_d = _MODOS_DIALOGO.get(modo_dialogo_lbl, "completo")
        modo_g = _MODOS_GUION.get(modo_guion_lbl, "auto")
        preview = (modo_d == "preview")
        necesita_ltx = bool(inc_cancion) or (bool(inc_e2 or inc_e4) and not preview)
        if necesita_ltx and not _LTX_PATHS:
            yield "❌ Descarga/inicializa LTX-2.5 primero (hace falta para lipsync y canción).", SKIP
            return

        nombres = [n for n, a in (("Etapa 2", inc_e2), ("Canción", inc_cancion), ("Etapa 4", inc_e4)) if a]
        lines.append("📋 Plan: " + " → ".join(nombres) +
                     (f" | diálogos: {'PREVIEW con imágenes' if preview else 'completo con lipsync'}"
                      if (inc_e2 or inc_e4) else ""))
        yield _snap(), SKIP

        def _run_dialog(etapa, hist, mid, fast):
            return ejecutar_etapa_dialogos(
                vp, tpl, personaje, etapa, _LTX_PATHS or {},
                historia_base=hist or "", model_id=mid, fast_mode_tts=bool(fast),
                regenerar_guion=(modo_g == "nuevo"), usar_guion_actual=(modo_g == "actual"),
                solo_preview=preview)

        def _run_cancion():
            song = vp.estado.get("etapa3", {}).get("song_wav", "")
            if not song or not os.path.exists(song):
                raise RuntimeError("Falta la canción: súbela y pulsa «💾 Guardar canción».")
            far5_dir = os.path.join(vp.video_dir, "etapa3_cancion", "planos_5s")
            tiene5 = os.path.isdir(far5_dir) and any(f.lower().endswith(".mp4") for f in os.listdir(far5_dir))
            if not tiene5:
                log("[AUTO] No hay clips 5s → generando (PASO 3.1)...")
                etapa3_paso1_generar_clips_5s(vp, tpl, personaje, _LTX_PATHS)
            if reconstruir_tl or not vp.timeline_items:
                log("[AUTO] Construyendo timeline de la canción (PASO 3.2)...")
                estilo_tl = cargar_plantilla(tpl).get("estilo", "got_talent")
                if estilo_tl == "la_voz":
                    build_song_timeline_lavoz(vp, tpl, personaje, song_audio_path=song,
                                              use_far_planes=["E", "F", "G"],
                                              intro_seconds=float(_UI_INTRO_S["v"] or 30))
                else:
                    build_song_timeline(vp, tpl, personaje, song_audio_path=song,
                                        use_far_planes=["E", "F", "G"])
            return etapa3_paso3_renderizar_secuencia(vp, tpl, personaje, _LTX_PATHS)

        pasos = []
        if inc_e2:
            pasos.append(("Etapa 2", lambda: _run_dialog("etapa2", historia, model_e2, fast_e2)))
        if inc_cancion:
            pasos.append(("Canción", _run_cancion))
        if inc_e4:
            pasos.append(("Etapa 4", lambda: _run_dialog("etapa4", "", model_e4, fast_e4)))

        for nombre, fn in pasos:
            lines.append(f"▶️ {nombre}...")
            yield _snap(), SKIP
            try:
                res = fn()
                if res and os.path.exists(str(res)):
                    last_video = res
                lines.append(f"   ✅ {nombre} lista → {os.path.basename(str(res))}")
            except Exception as e:
                import traceback
                log(f"[AUTO {nombre}] ❌ {e}\n{traceback.format_exc()[-1500:]}")
                lines.append(f"   ❌ {nombre}: {e}")
            yield _snap(), (last_video if last_video else SKIP)

        if render_final:
            if preview and (inc_e2 or inc_e4):
                lines.append("ℹ️ VIDEO FINAL omitido: en modo preview los videos son solo de validación.")
            else:
                try:
                    vf = render_video_final(vp, {"etapa2": bool(inc_e2), "etapa3": bool(inc_cancion),
                                                 "etapa4": bool(inc_e4)})
                    last_video = vf
                    lines.append(f"🏁 VIDEO FINAL → {os.path.basename(vf)}")
                except Exception as e:
                    lines.append(f"❌ VIDEO FINAL: {e}")
        lines.append("✔️ Automatización terminada.")
        yield _snap(), (last_video if last_video else SKIP)
    except Exception as e:
        import traceback
        log(f"[AUTO] ❌ {e}\n{traceback.format_exc()[-1500:]}")
        lines.append(f"❌ Error: {e}")
        yield _snap(), SKIP
    finally:
        _GPU_LOCK.release()

def ui_auto_e2_e4(tpl, personaje, historia, model_e2, model_e4, fast_e2, fast_e4,
                  modo_dialogo_lbl, modo_guion_lbl, render_final):
    yield from ui_automatizar(tpl, personaje, historia, model_e2, model_e4, fast_e2, fast_e4,
                              True, False, True, modo_dialogo_lbl, modo_guion_lbl, False, render_final)

def ui_auto_solo_cancion(tpl, personaje, reconstruir_tl):
    yield from ui_automatizar(tpl, personaje, "", "", "", False, False,
                              False, True, False, "", "", reconstruir_tl, False)

# ═══════════════════════════════════════════════════════════════
# v8 — PARCHE ADITIVO (solo UI). No modifica la lógica de las celdas anteriores:
#   1) Selección múltiple + «Regenerar seleccionados» en los timelines de E2, E3 y E4.
#   2) Contexto (prompt) para el guion de la Etapa 4 y casillas de contexto en Automatización.
# Cómo funciona: envuelve por nombre funciones ya existentes y SOLO actúa si hay un contexto
# escrito. Con las casillas vacías el comportamiento es idéntico al de antes.
# Las definiciones originales de _make_dialog_timeline / _make_song_timeline quedan arriba
# sin tocar; las de este bloque (mismo nombre) las sustituyen al construir la UI.
# ═══════════════════════════════════════════════════════════════
_CTX = {"e4_ui": "", "e2_auto": "", "e4_auto": "", "auto_run": False}

def _ctx_setter(clave):
    def _fn(txt):
        _CTX[clave] = (txt or "").strip()
    return _fn

def _ctx_cargar():
    # Al (re)cargar la página muestra lo que está realmente activo (evita contextos "fantasma").
    return _CTX["e4_ui"], _CTX["e2_auto"], _CTX["e4_auto"]

def _ctx_e4_activo():
    # Dentro de una automatización manda la casilla de la automatización; si está vacía,
    # se usa la de la sección Etapa 4.
    if _CTX["auto_run"] and _CTX["e4_auto"]:
        return _CTX["e4_auto"]
    return _CTX["e4_ui"]

# — Contexto para el guion de la ETAPA 4 (el prompt original no admitía historia) —
if not getattr(build_dialogo_final_system_prompt, "_ctx_wrapped", False):
    _build_final_orig = build_dialogo_final_system_prompt
    def _build_final_ctx(personaje_key, *a, **k):
        base = _build_final_orig(personaje_key, *a, **k)
        ctx = _ctx_e4_activo()
        if not ctx:
            return base
        marca = "REGLAS OBLIGATORIAS E INVIOLABLES:"
        bloque = f"Contexto a incorporar (historia / actuación del concursante): {ctx}\n\n"
        log(f"[CTX E4] Contexto aplicado al guion de la Etapa 4 ({len(ctx)} caracteres).")
        return base.replace(marca, bloque + marca, 1) if marca in base else base + "\n\n" + bloque
    _build_final_ctx._ctx_wrapped = True
    build_dialogo_final_system_prompt = _build_final_ctx

# — Contexto de la ETAPA 2 desde Automatización (solo si esa casilla tiene texto) —
if not getattr(build_dialogo_inicial_system_prompt, "_ctx_wrapped", False):
    _build_inicial_orig = build_dialogo_inicial_system_prompt
    def _build_inicial_ctx(personaje_key, historia_base="", *a, **k):
        if _CTX["auto_run"] and _CTX["e2_auto"]:
            historia_base = _CTX["e2_auto"]
            log(f"[CTX E2] Contexto de Automatización aplicado ({len(historia_base)} caracteres).")
        return _build_inicial_orig(personaje_key, historia_base, *a, **k)
    _build_inicial_ctx._ctx_wrapped = True
    build_dialogo_inicial_system_prompt = _build_inicial_ctx

# — Marca "estoy dentro de una automatización" (mismo nombre → el cableado existente lo recoge) —
import functools
if not getattr(ui_automatizar, "_ctx_wrapped", False):
    _ui_automatizar_base = ui_automatizar
    @functools.wraps(_ui_automatizar_base)
    def ui_automatizar(*args, **kwargs):
        _CTX["auto_run"] = True
        try:
            yield from _ui_automatizar_base(*args, **kwargs)
        finally:
            _CTX["auto_run"] = False
    ui_automatizar._ctx_wrapped = True

# — Regeneración por lote (reutiliza los handlers individuales ya existentes) —
def _regen_lote(sel, regen_fn, nombre_fn):
    if not sel:
        yield "ℹ️ No hay nada seleccionado. Marca uno o más con la casilla «Elegir»."
        return
    lineas = [f"🔄 Regenerando {len(sel)} seleccionado(s), uno tras otro (seed nueva en cada uno)..."]
    yield "\n".join(lineas)
    ok = 0
    for k, item in enumerate(sel, 1):
        lineas.append(f"▶️ ({k}/{len(sel)}) {nombre_fn(item)}...")
        yield "\n".join(lineas)
        res = str(regen_fn(item) or "").strip()
        if res == _BUSY_MSG:
            lineas.append(f"{_BUSY_MSG}\n⛔ Lote detenido.")
            yield "\n".join(lineas)
            return
        bien = res.startswith("✅")
        ok += 1 if bien else 0
        primera = (res.splitlines() or [""])[0][:200] or ("✅ listo" if bien else "❌ sin respuesta")
        lineas.append("   " + primera)
        yield "\n".join(lineas)
    lineas.append(f"✔️ Lote terminado: {ok}/{len(sel)} regenerados.")
    yield "\n".join(lineas)




# ═══════════════════════════════════════════════════════════════
# v9 — PARCHE ANTI-REGENERACIÓN (solo UI, aditivo; no cambia ninguna otra celda)
#   Regla: un botón de etapa SOLO genera clips si esa etapa NO tiene ninguno.
#   Si ya tiene clips → únicamente ENSAMBLA/RENDERIZA lo que existe.
#   Para rehacer algo se usan los botones de regenerar (individual o «seleccionados»).
#   Cómo: envuelve por nombre 2 funciones de pipeline ya existentes. Las originales
#   quedan intactas y se llaman tal cual cuando la etapa está vacía.
# ═══════════════════════════════════════════════════════════════
def _v9_clip_ok(p):
    try:
        return bool(p) and os.path.exists(p) and os.path.getsize(p) > 10000
    except Exception:
        return False

# ── Etapa 3 (canción): render = ensamblar, nunca regenerar lo que ya existe ──────────
if not getattr(etapa3_paso3_renderizar_secuencia, "_v9", False):
    _v9_orig_render3 = etapa3_paso3_renderizar_secuencia
    _V9_MARK = "v9-reuse"

    def etapa3_paso3_renderizar_secuencia(vp, plantilla_slug, personaje_key, ltx_paths,
                                          fps=24, forzar_lipsync=False):
        _orig = lambda: _v9_orig_render3(vp, plantilla_slug, personaje_key, ltx_paths, fps, forzar_lipsync)
        song_wav = vp.estado.get("etapa3", {}).get("song_wav", "")
        if forzar_lipsync or not song_wav or not os.path.exists(song_wav) or not vp.timeline_items:
            return _orig()                       # forzado, o el original ya da su error claro
        clips_dir = os.path.join(vp.video_dir, "etapa3_cancion", "clips_renderizados")
        song_dur = _ffprobe_duration(song_wav) or 0.0
        existentes, faltan, t = [], [], 0.0
        for it in vp.timeline_items:
            dur = float(it.get("dur_s", 0))
            if it.get("tipo") == "lipsync_15s":
                if _v9_clip_ok(os.path.join(clips_dir, f"{it['clip_id']}.mp4")):
                    existentes.append(it)
                elif min(dur, max(0.1, song_dur - t)) >= 0.5:   # igual que el render: sin audio no cuenta
                    faltan.append(it["clip_id"])
            t += dur
        if not existentes:
            return _orig()                       # etapa vacía → genera normalmente
        if faltan:
            raise RuntimeError(
                f"La canción ya tiene {len(existentes)} lipsync, pero faltan {len(faltan)} "
                f"({', '.join(faltan[:8])}{'…' if len(faltan) > 8 else ''}). No se genera nada "
                f"automáticamente: márcalos en el timeline y pulsa «Regenerar seleccionados».")
        # Solo ensamblar: los lipsync existentes se marcan «vigentes» durante esta llamada
        guardado = [(it, it.get("estado"), it.get("sig")) for it in existentes]
        sig_prev = globals()["_sig_lipsync_cancion"]
        globals()["_sig_lipsync_cancion"] = lambda *a, **k: _V9_MARK
        for it in existentes:
            it["estado"], it["sig"] = "completado", _V9_MARK
        try:
            log("[PASO 3.3] Lipsync ya generados → solo se ensambla (no se regenera nada).")
            return _v9_orig_render3(vp, plantilla_slug, personaje_key, ltx_paths, fps, False)
        finally:
            globals()["_sig_lipsync_cancion"] = sig_prev
            for it, est, sg in guardado:         # deja el estado exactamente como estaba
                it["estado"] = est
                if sg is None:
                    it.pop("sig", None)
                else:
                    it["sig"] = sg
            try:
                vp.save()
            except Exception:
                pass
    etapa3_paso3_renderizar_secuencia._v9 = True

# ── Etapas 2 y 4 (diálogos): si ya hay clips lipsync, solo ensamblar ────────────────
#    «Ejecutar completa (guion NUEVO)» y el PREVIEW pasan directo al original (sin cambios).
if not getattr(ejecutar_etapa_dialogos, "_v9", False):
    _v9_orig_dialogos = ejecutar_etapa_dialogos

    def ejecutar_etapa_dialogos(vp, plantilla_slug, personaje_key, etapa, ltx_paths, *args, **kw):
        if kw.get("regenerar_guion") or kw.get("solo_preview"):
            return _v9_orig_dialogos(vp, plantilla_slug, personaje_key, etapa, ltx_paths, *args, **kw)
        guion = (vp.estado.get(etapa, {}) or {}).get("guion_json") or {}
        items = _items_validos_guion(guion)
        hay = [it for it in items
               if _v9_clip_ok(_frag_paths(vp, etapa, it["idx"], it["hablante"])["mp4"])]
        if not hay:
            return _v9_orig_dialogos(vp, plantilla_slug, personaje_key, etapa, ltx_paths, *args, **kw)
        if len(hay) < len(items):
            falt = [it["idx"] for it in items if it not in hay]
            raise RuntimeError(
                f"{etapa} ya tiene {len(hay)} clip(s) lipsync, pero faltan {len(falt)} "
                f"(fragmentos {', '.join('#%d' % i for i in falt[:8])}{'…' if len(falt) > 8 else ''}). "
                f"No se genera nada automáticamente: usa «🔄 Regenerar lipsync» o "
                f"«Regenerar seleccionados» en esos fragmentos.")
        log(f"[{etapa.upper()}] Ya tiene {len(hay)} clips lipsync → solo se ensambla (no se regenera nada).")
        _reensamblar_si_completo(vp, etapa, guion, kw.get("fps", 24))
        return (vp.estado.get(etapa, {}) or {}).get("video_final", "")
    ejecutar_etapa_dialogos._v9 = True


# ═══════════════════════════════════════════════════════════════
# UI NATIVA DEL NOTEBOOK (ipywidgets) — CELDA 18
# Misma estructura, pestañas y funcionalidades de siempre, ahora
# renderizadas DENTRO del notebook: sin servidor web, sin puertos
# y sin enlaces externos.
# ═══════════════════════════════════════════════════════════════

_UI_INTRO_S = {"v": 30.0}     # segundos iniciales de reacciones (La Voz)
_TICKS = {}                   # listas dinámicas re-ejecutables (timelines)

# ── Plantillas: el combo muestra NOMBRES y admite escribir cualquier ──
#    valor (nombre o slug); el slug real se resuelve al leer. ─────────
_TPL_MAP = {"n2s": {}, "s2n": {}}

def _tpl_refresh(pair=None):
    pair = pair or ui_refresh_tpl()
    choices, val = pair
    _TPL_MAP["n2s"] = dict(choices or [])
    _TPL_MAP["s2n"] = {s: n for n, s in (choices or [])}
    update_dd(tpl_dd, list(_TPL_MAP["n2s"].keys()),
              _TPL_MAP["s2n"].get(val, val or ""))

def _tpl_val():
    v = (tpl_dd.value or "").strip()
    return _TPL_MAP["n2s"].get(v, v)

# ── Videos disponibles: etiqueta ↔ ruta ─────────────────────────
_VID_MAP = {"l2p": {}}

def _vid_refresh(pair):
    choices, val = pair
    _VID_MAP["l2p"] = {lbl: p for lbl, p in (choices or [])}
    update_dd(video_selector, list(_VID_MAP["l2p"].keys()),
              next((l for l, p in _VID_MAP["l2p"].items() if p == val), val or ""))

def _vid_val():
    v = (video_selector.value or "").strip()
    return _VID_MAP["l2p"].get(v, v)

# ═══════════════════════════════════════════════════════════════
# SECCIÓN SUPERIOR: plantilla + nuevo video
# ═══════════════════════════════════════════════════════════════
tpl_dd = combo("📁 Plantilla activa", [], value=_CUR_TPL or "")
new_tpl_box = text("Nueva plantilla", value="Mi Plantilla")
new_tpl_style = dd("Estilo de plantilla",
                   [("Got Talent (actual)", "got_talent"),
                    ("La Voz (giros de jueces)", "la_voz")], value="got_talent")
btn_crear_tpl = btn("➕ Crear", primary=True)
btn_refresh_tpl = btn("🔄")

personaje = dd("🎭 Concursante", list(PERSONAJE_OPCIONES.keys()), value="Mujer")
p_reemplazar = dd("🔄 Reemplazar en plantilla", list(PERSONAJE_OPCIONES.keys()), value="Mujer")
btn_nuevo_video = btn("🎬 Crear NUEVO video", primary=True)

status_main = out("Estado", lines=1)
video_dir_box = out("Directorio", lines=1)
set_value(video_dir_box, _CUR_VP_DIR)

_tpl_top = col(tpl_dd, row(new_tpl_box, new_tpl_style, btn_crear_tpl, btn_refresh_tpl))
_demo_top = col(personaje, p_reemplazar, btn_nuevo_video)

# ═══════════════════════════════════════════════════════════════
# PESTAÑA: REANUDAR VIDEO EXISTENTE
# ═══════════════════════════════════════════════════════════════
video_selector = combo("📂 Videos disponibles", [])
btn_cargar = btn("▶️ Cargar", primary=True)
btn_refprog = btn("🔄 Refrescar")
btn_listar = btn("📋 Listar")
progreso_box = out("Estado del proyecto", lines=18)
progreso_gallery = gallery(cols=4, on_pick=None)
video_activo_label = out("Video activo", lines=1)
set_value(video_activo_label, os.path.basename(_CUR_VP_DIR) if _CUR_VP_DIR else "Ninguno")
btn_abrir = btn("📁 Ruta")
ruta_label = out("Ruta completa", lines=1)
set_value(ruta_label, _CUR_VP_DIR)

def _e1_gal_items():
    return _gallery_images(_CUR_VP_DIR) if _CUR_VP_DIR and os.path.isdir(_CUR_VP_DIR) else []

def _after_progreso():
    prog, gal = ui_refrescar_progreso()
    set_value(progreso_box, prog)
    progreso_gallery.refresh(gal)
    set_value(video_activo_label, os.path.basename(_CUR_VP_DIR) if _CUR_VP_DIR else "Ninguno")
    set_value(ruta_label, _CUR_VP_DIR)

def _after_scan():
    try:
        prog, gal, sel, ruta, ch = ui_scan_ultimo_video()
        set_value(progreso_box, prog); progreso_gallery.refresh(gal)
        set_value(video_activo_label, os.path.basename(sel) if sel else "Ninguno")
        set_value(ruta_label, ruta)
        _vid_refresh((ch, sel))
        for t in _TICKS.values():
            t.refresh()
    except Exception as e:
        set_value(progreso_box, f"❌ {e}")

tab_reanudar = col(
    row(video_selector, btn_cargar, btn_refprog, btn_listar),
    progreso_box,
    progreso_gallery.box,
    row(video_activo_label, btn_abrir),
    ruta_label,
)

# ═══════════════════════════════════════════════════════════════
# PESTAÑA: ASSETS DE PLANTILLA (JUECES INDEPENDIENTES)
# ═══════════════════════════════════════════════════════════════
_J_IMG, _J_AUD = {}, {}
_juez_cols = []
for _j in range(1, 5):
    _J_IMG[_j] = upload("Imagen", accept=".png,.jpg,.jpeg")
    _J_AUD[_j] = upload("Audio(s)", accept=".wav,.mp3,.m4a", multiple=True)
    _juez_cols.append(col(L(f"**Juez {_j}**"), _J_IMG[_j], _J_AUD[_j]))

esc_cercano = upload("plano_cercano.png", accept=".png,.jpg")
escs_lejanos = upload("planos_lejanos 1..3", accept=".png,.jpg", multiple=True)
esc_closeup = upload("plano_closeup.png (referencia de D con H3)", accept=".png,.jpg")
reac1 = upload("Reacciones 1ª mitad", accept=".mp4", multiple=True)
reac2 = upload("Reacciones 2ª mitad", accept=".mp4", multiple=True)

_LV_UP = {}
_lv_rows = []
for _j in range(1, 5):
    _cells = [L(f"**Juez {_j}**")]
    for _st, _lbl in (("a", "Antes de girarse"), ("g", "Girándose (obligatorio)"), ("d", "Ya girado")):
        _LV_UP[( _j, _st)] = upload(_lbl, accept=".mp4", multiple=True)
        _cells.append(_LV_UP[(_j, _st)])
    _lv_rows.append(row(*_cells))

btn_assets = btn("💾 Guardar TODOS los assets")
btn_transcribe_judges = btn("🗣️ Transcribir audios de jueces ahora")
assets_status = out("Estado assets/transcripción", lines=8)

tab_assets = col(
    L("### 👨‍⚖️ Jueces — Imagen + Audio(s) por separado"),
    md("⚠️ **Al subir audios de jueces, la transcripción previa se borra** "
       "(se re-transcribirá automáticamente al ejecutar Etapa 2/4 o usando el botón de abajo)."),
    row(*_juez_cols),
    md("---"),
    row(esc_cercano, escs_lejanos, esc_closeup),
    row(reac1, reac2),
    accordion("🎤 Reacciones La Voz por juez (solo plantillas La Voz)",
              md("Sube clips separados por juez y estado. Cada juez necesita al menos un clip «Girando»."),
              *_lv_rows, open=False),
    row(btn_assets, btn_transcribe_judges),
    assets_status,
)

# ═══════════════════════════════════════════════════════════════
# PESTAÑA: ETAPA 1 — IMÁGENES A→G
# ═══════════════════════════════════════════════════════════════
e1_live_gallery = gallery(cols=6, thumb=260, on_pick=None, pick_label="✔️ Usar")
e1_sel_key = radio("Imagen seleccionada", ["A", "B", "C", "D", "E", "F", "G"], value="A")
btn_e1_regen = btn("🔁 Regenerar seleccionada", primary=True)
e1_regen_status = out("Estado regeneración", lines=2)

def _e1_pick(key):
    if key in ("A", "B", "C", "D", "E", "F", "G"):
        e1_sel_key.value = key
e1_live_gallery.on_pick = _e1_pick
e1_live_gallery.pick_label = "✔️ Usar"

e1_a_on = chk("Usar mi prompt de A", value=False)
e1_a_txt = text("Prompt de A (editable)", rows=6)
btn_e1_a_load = btn("📥 Cargar prompt automático actual")
e1_a_msg = md()

img_engine_rd = radio("🖼️ Motor de imagen", list(IMG_ENGINE_LABELS.values()),
                      value=IMG_ENGINE_LABELS[globals().get("IMG_ENGINE", "h3")])
img_res_rd = radio("📐 Resolución (H3-Image)", ["2K", "4K"],
                   value=globals().get("IMG_RES", "2K"))
img_speed_rd = radio("⚡ Velocidad (H3-Image)",
                     ["Turbo 2 pasos", "Balanced 4 pasos", "Quality 6 pasos"],
                     value={2: "Turbo 2 pasos", 4: "Balanced 4 pasos", 6: "Quality 6 pasos"}[globals().get("IMG_SPEED", 2)])
img_engine_msg = md()

edad = num("Edad", value=28)
vestuario = text("Vestuario", value="vestido elegante de gala")
planos = radio("Planos lejanos", [1, 2, 3], value=2)
dq = combo("Diffusion quant", list(QWEN_IMAGE_DIFFUSION_QUANTS.keys()),
           value=list(QWEN_IMAGE_DIFFUSION_QUANTS.keys())[3])
eq = combo("Encoder quant", list(QWEN_VL_ENCODERS.keys()),
           value=list(QWEN_VL_ENCODERS.keys())[0])
mq = combo("mmproj quant", list(QWEN_VL_MMPROJ.keys()),
           value=list(QWEN_VL_MMPROJ.keys())[0])
stA = slider("Steps A", 5, 40, 18)
stE = slider("Steps edit", 5, 40, 18)
cfg_v = slider("CFG", 1.0, 10.0, 6.0, step=0.5)
seed_v = num("Seed (-1=random)", value=-1)

_E1_KEYS = ["A", "B", "C", "D", "E", "F", "G"]
_E1_UPLOAD, _E1_BTN, _E1_CONT, _E1_STATUS, _E1_PREV = {}, {}, {}, {}, {}
_e1_pasos = []
_pasos_md = {
    "A": "### 🔑 PASO A — Imagen Base",
    "B": "### 🔑 PASO B — Cuerpo Completo",
    "C": "### PASO C — Plano Cercano en Escenario",
    "D": "### PASO D — Close-up",
}
for _k in _E1_KEYS:
    _E1_UPLOAD[_k] = upload(f"📤 Subir {_k}", accept=".png,.jpg,.jpeg")
    _E1_BTN[_k] = btn(f"▶️ Generar/Subir {_k}", primary=True)
    _E1_CONT[_k] = btn(f"⏩ Continuar desde {_k}")
    _E1_STATUS[_k] = out(f"Estado {_k}", lines=2)
    _E1_PREV[_k] = img_w()
    fila = row(_E1_UPLOAD[_k], _E1_BTN[_k], _E1_CONT[_k]) if _k in "ABCDE" \
        else row(_E1_UPLOAD[_k], _E1_BTN[_k])
    _e1_pasos.append(col(md(_pasos_md.get(_k, "### PASOS E/F/G — Planos Lejanos")),
                         fila, _E1_STATUS[_k], _E1_PREV[_k]))
    if _k == "D":
        _e1_pasos.append(md("---"))

btn_e1_todo = btn("▶️ EJECUTAR ETAPA 1 COMPLETA", primary=True)
e1_status = out("Estado Etapa 1", lines=2)
e1_gallery = gallery(cols=4, thumb=280)

tab_e1 = col(
    L("🖼️ Imágenes generadas — pulsa «✔️ Usar» bajo una miniatura para seleccionarla"),
    e1_live_gallery.box,
    row(e1_sel_key, btn_e1_regen),
    e1_regen_status,
    accordion("✏️ Prompt de A (opcional — 2ª opción al método automático)",
              md("Con H3-Image, A es la imagen maestra (plano cercano + cuerpo completo) y B no se genera. "
                 "Si activas la casilla, A usa TU texto tal cual."),
              e1_a_on, e1_a_txt, row(btn_e1_a_load, e1_a_msg), open=False),
    L("### ⚙️ Parámetros"),
    row(img_engine_rd, img_res_rd, img_speed_rd),
    img_engine_msg,
    row(edad, vestuario, planos),
    row(dq, eq, mq),
    row(stA, stE, cfg_v, seed_v),
    md("---"),
    *_e1_pasos,
    md("---"),
    md("### 🚀 MODO RÁPIDO: Ejecutar Etapa 1 Completa"),
    btn_e1_todo,
    e1_status,
    e1_gallery.box,
)

# ═══════════════════════════════════════════════════════════════
# PESTAÑA: MODELOS LTX (Wan2GP)
# ═══════════════════════════════════════════════════════════════
ltx_engine_rd = radio("🎞️ Motor LTX a usar", list(LTX_ENGINE_LABELS.values()),
                       value=LTX_ENGINE_LABELS[globals().get("LTX_ENGINE", "2.5")])
ltx_engine_msg = md()
ltx_preset_dd = dd("Preset", list(LTX23_PRESETS.keys()), value=DEFAULT_LTX23_PRESET)
btn_ltx_dl = btn("⬇️ Descargar e inicializar LTX")
ltx_status = out("Estado LTX", lines=7)
btn_ltx_check = btn("🧪 Probar entorno LTX (diagnóstico lipsync)")
ltx_check_status = out("Diagnóstico entorno LTX", lines=4)

tab_ltx = col(
    ltx_engine_rd, ltx_engine_msg, ltx_preset_dd,
    md("\n".join(f"- **{k}**: {v['desc']}" for k, v in LTX23_PRESETS.items())),
    btn_ltx_dl, ltx_status, btn_ltx_check, ltx_check_status,
)

# ═══════════════════════════════════════════════════════════════
# PESTAÑA: VOZ DEL CONCURSANTE
# ═══════════════════════════════════════════════════════════════
voice_state_box = out("📊 Estado actual de la voz", lines=5)
set_value(voice_state_box, ui_show_voice_state())
btn_show_voice_state = btn("🔄 Actualizar estado de voz")

contestant_audio_upload = upload("🎵 Audio del concursante",
                                 accept=".wav,.mp3,.m4a,.flac,.ogg")
btn_process_contestant = btn("⚙️ Procesar y transcribir", primary=True)
contestant_upload_status = out("Estado del procesamiento", lines=5)
contestant_transcription_box = text("📝 Transcripción detectada (editable)", rows=3)
contestant_lang_box = out("Idioma", lines=1)
preview_text_clone = text("Texto para el preview", value=PREVIEW_TEXT_ES, rows=2)
btn_gen_clone_preview = btn("▶️ Generar preview clonado", primary=True)
btn_validate_clone = btn("✅ Validar esta voz para el guion", primary=True)
clone_preview_status = out("Estado del preview", lines=3)
clone_preview_audio = audio_w()

design_instruct_box = text("✏️ Descripción de la voz (en inglés para mejores resultados)", rows=3,
                          placeholder="A young female, cheerful, speaking clearly with natural warmth, Spanish speaking")
preview_text_design = text("Texto para el preview", value=PREVIEW_TEXT_ES, rows=2)
btn_gen_design_preview = btn("▶️ Generar preview VoiceDesign", primary=True)
btn_adopt_design = btn("✅ Usar esta voz como referencia y validar", primary=True)
design_preview_status = out("Estado del diseño", lines=4)
design_preview_audio = audio_w()

btn_validate_final = btn("✅ CONFIRMAR voz como lista para el guion", primary=True)
btn_voice_state_refresh = btn("🔄 Refrescar estado")
voice_validation_final_box = out("✅ Estado de validación final", lines=4)

_opA = col(
    md("Sube un audio claro de **mínimo 3 segundos**. Se transcribirá automáticamente "
       "para mejorar la calidad de clonación."),
    row(contestant_audio_upload, btn_process_contestant),
    contestant_upload_status,
    row(contestant_transcription_box, contestant_lang_box),
    md("#### 🔊 Preview de clonación — valida antes de comprometerte"),
    preview_text_clone,
    row(btn_gen_clone_preview, btn_validate_clone),
    clone_preview_status,
    clone_preview_audio,
)
_opB = col(
    md("Describe la voz que quieres. Se generará una **muestra de audio**. "
       "Si te gusta, la adoptamos como referencia y el guion completo usará "
       "**clonación** de esa voz para consistencia máxima."),
    md("**Ejemplos de descripción:**\n"
       "- `A young female, cheerful, singing naturally, Spanish speaking`\n"
       "- `A teenage girl, shy but expressive, soft and emotional, Spanish`\n"
       "- `A mature woman, warm and determined, clear pronunciation, Spanish`\n"
       "- `A young male, confident, energetic, moderate pitch, Spanish`"),
    design_instruct_box,
    preview_text_design,
    row(btn_gen_design_preview, btn_adopt_design),
    design_preview_status,
    design_preview_audio,
    md("ℹ️ Al pulsar **'Usar esta voz como referencia'**, el audio del preview se convierte "
       "en la referencia de clonación. A partir de ese momento, el guion completo clona esa voz."),
)
tab_voz = col(
    W.HTML('''<div style="background:linear-gradient(135deg,#1a1a2e,#16213e);
        border:2px solid #6a11cb;border-radius:12px;padding:14px;margin-bottom:10px;">
        <p style="color:#b0b8ff;margin:0;font-size:0.95em;">
        ✨ <b>Pipeline de voz consistente:</b> Cualquier voz que configures aquí
        se usará mediante <b>clonación</b> en TODOS los fragmentos del guion
        (tanto Etapa 2 como Etapa 4), garantizando consistencia total.
        </p></div>'''),
    voice_state_box,
    btn_show_voice_state,
    tabs(("🎤 Opción A — Subir mi audio (clonación directa)", _opA),
         ("🎨 Opción B — Diseñar voz (VoiceDesign → Referencia)", _opB)),
    md("---"),
    row(btn_validate_final, btn_voice_state_refresh),
    voice_validation_final_box,
)

# ═══════════════════════════════════════════════════════════════
# LISTAS DINÁMICAS (timelines y clips 5s) — se reconstruyen al
# pulsar «Actualizar» o al terminar una regeneración.
# ═══════════════════════════════════════════════════════════════
def _make_dialog_timeline(etapa, status_box):
    """Timeline de fragmentos de diálogo con casilla «Elegir», clip y regeneración."""
    def _builder():
        data = ui_filas_timeline_dialogo(etapa)
        kids = [md(data["msg"])]
        chks = []
        for r in data["rows"]:
            c = chk("Elegir")
            chks.append((r["idx"], c))
            media = video_w(r["video"]) if r["video"] else (
                audio_w(r["audio"]) if r["audio"] else md("—"))
            b = btn("🔄 Regenerar lipsync (LTX)", small=True)
            bind(b, lambda et=etapa, i=r["idx"]:
                    ui_regen_clip_dialogo(et, i, _tpl_val(), personaje.value),
                 outputs=[status_box], after=[lambda: refresher.refresh()])
            kids.append(row(col(c), col(md(r["md"])), col(media), col(b),
                            weights=[1, 5, 3, 2]))
        if chks:
            def _mark(v):
                for _i, c in chks:
                    c.value = v
            b_all = btn("☑️ Marcar todos", small=True)
            b_none = btn("⬜ Desmarcar todos", small=True)
            b_go = btn("🔄 Regenerar seleccionados (LTX)")
            b_all.on_click(lambda _e: _mark(True))
            b_none.on_click(lambda _e: _mark(False))

            def _lote():
                sel = [i for i, c in chks if c.value]
                yield from _regen_lote(
                    sel,
                    lambda i: ui_regen_clip_dialogo(etapa, i, _tpl_val(), personaje.value),
                    lambda i: f"fragmento #{int(i):02d}")
            bind(b_go, _lote, outputs=[status_box], after=[lambda: refresher.refresh()])
            kids.append(row(b_all, b_none, b_go))
        return kids
    refresher = Refresher(_builder)
    return refresher

def _make_song_timeline(status_box):
    """Timeline de la canción: clips lipsync con regeneración individual y por lote."""
    def _builder():
        data = ui_filas_timeline_cancion()
        kids = [md(data["msg"])]
        chks = []
        for r in data["rows"]:
            if not r["lipsync"]:
                kids.append(md(r["md"]))
                continue
            c = chk("Elegir")
            chks.append((r["clip_id"], c))
            b = btn("🔄 Regenerar lipsync (LTX)", small=True)
            bind(b, lambda cid=r["clip_id"]:
                    ui_regen_clip_cancion(cid, _tpl_val(), personaje.value),
                 outputs=[status_box], after=[lambda: refresher.refresh()])
            kids.append(row(col(c), col(md(r["md"])), col(video_w(r["video"])), col(b),
                            weights=[1, 5, 3, 2]))
        if chks:
            def _mark(v):
                for _i, c in chks:
                    c.value = v
            b_all = btn("☑️ Marcar todos", small=True)
            b_none = btn("⬜ Desmarcar todos", small=True)
            b_go = btn("🔄 Regenerar seleccionados (LTX)")
            b_all.on_click(lambda _e: _mark(True))
            b_none.on_click(lambda _e: _mark(False))

            def _lote():
                sel = [cid for cid, c in chks if c.value]
                yield from _regen_lote(
                    sel,
                    lambda cid: ui_regen_clip_cancion(cid, _tpl_val(), personaje.value),
                    lambda cid: f"clip {cid}")
            bind(b_go, _lote, outputs=[status_box], after=[lambda: refresher.refresh()])
            kids.append(row(b_all, b_none, b_go))
        return kids
    refresher = Refresher(_builder)
    return refresher

def _make_clips5s_panel(status_box):
    """Lista de clips 5s lejanos: ver, regenerar (LTX) o reemplazar por un clip propio."""
    def _builder():
        data = ui_filas_clips5s()
        kids = [md(data["msg"])]
        for r in data["rows"]:
            up = upload("Reemplazar con un clip de mi PC",
                        accept=".mp4,.mov,.webm,.mkv,.avi")
            b_regen = btn("🔄 Regenerar (LTX)", small=True)
            b_up = btn("📤 Usar mi clip", small=True)
            bind(b_regen, lambda p=r["path"]:
                    ui_regen_clip5s_fila(p, personaje.value, seed_5s.value),
                 outputs=[status_box], after=[lambda: refresher.refresh()])
            bind(b_up, lambda p=r["path"]:
                    ui_reemplazar_clip5s(p, upload_first(up)),
                 outputs=[status_box], after=[lambda: refresher.refresh()])
            kids.append(row(col(md(r["md"]), up), col(video_w(r["path"])),
                            col(b_regen, b_up), weights=[4, 3, 2]))
        return kids
    refresher = Refresher(_builder)
    return refresher

# ═══════════════════════════════════════════════════════════════
# PESTAÑA: ETAPA 3 — CANCIÓN
# ═══════════════════════════════════════════════════════════════
song_file = upload("Audio canción", accept=".wav,.mp3,.m4a,.flac")
intro_seconds = num("Segundos iniciales de reacciones (La Voz)", value=30,
                    minimum=0, maximum=120)
btn_song = btn("💾 Guardar canción")
song_status = out("Estado canción", lines=2)

far_res_dd = dd("📐 Resolución clips lejanos", LTX_RES_CHOICES, value=LTX_UI_CFG["far_res"])
far_aspect_dd = dd("📏 Aspect ratio (lejanos)", LTX_ASPECT_CHOICES, value=LTX_UI_CFG["far_aspect"])
far_dur_dd = dd("⏱️ Duración del fragmento", ["2s", "3s", "5s"],
               value=f"{int(LTX_UI_CFG['far_dur'])}s")
seed_5s = num("Seed", value=-1)
btn_gen5s_E = btn("▶️ Clip E", primary=True)
btn_gen5s_F = btn("▶️ Clip F", primary=True)
btn_gen5s_G = btn("▶️ Clip G", primary=True)
btn_gen5s_all = btn("🚀 Todos los clips 5s")
btn_gen5s_Ex = btn("➕ Clip E+ (otro de E)")
btn_gen5s_Fx = btn("➕ Clip F+ (otro de F)")
btn_gen5s_Gx = btn("➕ Clip G+ (otro de G)")
clips5s_status = out("Estado clips 5s", lines=2)
clips5s_gallery = gallery(cols=3, thumb=260)

clip_path_in = text("Ruta del clip")
seed_regen5s = num("Seed", value=-1)
btn_regen5s = btn("🔄 Regenerar")
regen5s_status = out("Estado", lines=2)

btn_list5s = btn("🔄 Actualizar lista de clips 5s")
clips5s_st2 = out("Estado (clips 5s)", lines=2)
_TICKS["c5s"] = _make_clips5s_panel(clips5s_st2)
add5s_key = radio("Imagen/plano", ["E", "F", "G"], value="E")
add5s_file = upload("Video del PC", accept=".mp4,.mov,.webm,.mkv,.avi")
btn_add5s = btn("📤 Añadir clip")

btn_tl = btn("📊 Construir timeline")
tl_status = out("Estado timeline", lines=2)
tl_html = W.HTML("<div style='background:#1a1a1a;border:1px solid #444;"
                 "border-radius:8px;padding:8px;min-height:50px;"
                 "color:#aaa;font-family:monospace;'>Timeline aparecerá aquí.</div>")

btn_tl_frag = btn("🔄 Actualizar fragmentos")
regen_tl_st_e3 = out("Estado de regeneración (canción)", lines=2)
_TICKS["e3"] = _make_song_timeline(regen_tl_st_e3)

song_res_dd = dd("📐 Resolución lipsync canción", LTX_RES_CHOICES, value=LTX_UI_CFG["song_res"])
song_aspect_dd = dd("📏 Aspect ratio (canción)", LTX_ASPECT_CHOICES, value=LTX_UI_CFG["song_aspect"])
btn_render3 = btn("▶️ Renderizar Etapa 3", primary=True)
e3_status = out("Estado Etapa 3", lines=2)
e3_video = video_w()

tab_e3 = col(
    row(song_file, intro_seconds, btn_song),
    song_status,
    L("### 🎬 PASO 3.1 — Clips 5s (validación individual)"),
    row(far_res_dd, far_aspect_dd, far_dur_dd),
    row(seed_5s, btn_gen5s_E, btn_gen5s_F, btn_gen5s_G, btn_gen5s_all),
    row(btn_gen5s_Ex, btn_gen5s_Fx, btn_gen5s_Gx),
    clips5s_status,
    clips5s_gallery.box,
    accordion("🔄 Regenerar clip 5s específico",
               row(clip_path_in, seed_regen5s, btn_regen5s), regen5s_status, open=False),
    accordion("🎞️ Clips 5s lejanos — ver, regenerar y subir los tuyos",
               md("Cada clip muestra su video, **🔄 Regenerar (LTX)** (con la seed de arriba; si LTX falla "
                  "se conserva el anterior) y **📤 Usar mi clip** para reemplazarlo por un video de tu PC "
                  "(se convierte a 1152x704, 24 fps, sin audio, 5 s). El resto del pipeline no cambia."),
               row(btn_list5s, clips5s_st2),
               _TICKS["c5s"],
               md("**➕ Añadir un clip nuevo desde mi PC** (como extra para la distribución):"),
               row(add5s_key, add5s_file, btn_add5s), open=False),
    build_reacciones_gen_ui(tpl_dd, _tpl_val),
    L("### 📊 PASO 3.2 — Timeline"),
    btn_tl, tl_status, tl_html,
    L("### 🧩 Timeline por fragmentos (regenerar lipsync clip a clip)"),
    md("Cada clip lipsync muestra su video y un botón **🔄 Regenerar lipsync (LTX)** que rehace "
       "solo ese tramo con seed nueva (si LTX falla se conserva el anterior). "
       "Al pulsar «Renderizar Etapa 3», los lipsync ya hechos se reutilizan."),
    row(btn_tl_frag, regen_tl_st_e3),
    _TICKS["e3"],
    L("### 🎤 Resolución de los clips lipsync de la canción"),
    row(song_res_dd, song_aspect_dd),
    L("### ▶️ PASO 3.3 — Renderizar"),
    btn_render3, e3_status, e3_video,
)

# ═══════════════════════════════════════════════════════════════
# PESTAÑA: ETAPA 2 — DIÁLOGOS INICIALES
# ═══════════════════════════════════════════════════════════════
e2_dlg_res = dd("📐 Resolución lipsync diálogos", LTX_RES_CHOICES, value=LTX_UI_CFG["dlg_res"])
e2_dlg_asp = dd("📏 Aspect ratio (diálogos)", LTX_ASPECT_CHOICES, value=LTX_UI_CFG["dlg_aspect"])
historia_box = text("Historia personal del concursante", rows=4,
                    placeholder="Ej: 'Perdió su trabajo, cuida a sus hijos sola, "
                                "la música es su única salida...'")
model_id_e2 = combo("Modelo xKiro para guion", list(XKIRO_MODEL_OPTIONS.values()),
                   value=DEFAULT_XKIRO_TEXT_MODEL_ID)
fast_mode_e2 = chk("Fast Mode TTS (sin transcripción ref)")
btn_e2_regen_guion = btn("📝 Generar solo guion (sin TTS)")
btn_e2_actual = btn("⏯️ Generar Etapa 2 con guion actual", primary=True)
btn_e2 = btn("▶️ Ejecutar completa (guion NUEVO + TTS + video)")
btn_e2_preview = btn("🖼️ Preview con imágenes (audio + imagen, sin lipsync)")
btn_e2_continuar = btn("🎬 Continuar con lipsync (usa guion y audios del preview)", primary=True)
e2_status = out("Estado Etapa 2", lines=3)
e2_preview_video = video_w()
e2_video = video_w()

btn_tl_e2 = btn("🔄 Actualizar timeline E2")
regen_tl_st_e2 = out("Estado de regeneración (E2)", lines=2)
_TICKS["e2"] = _make_dialog_timeline("etapa2", regen_tl_st_e2)

etapa_sel_e2 = dd("Etapa", ["etapa2", "etapa4"], value="etapa2")
frag_idx_n = num("Índice fragmento (0-based)", value=0)
nuevo_txt = text("Nuevo texto (vacío=usar original)", rows=3)
btn_regen_frag = btn("🔄 Regenerar fragmento")
regen_frag_st = out("Estado", lines=2)

btn_ver_guion = btn("📄 Ver guion JSON (E2 + E4)")
guion_json_box = code("Guion JSON", rows=20)

etapa_edit_sel = dd("Etapa a editar", ["etapa2", "etapa4"], value="etapa2")
btn_cargar_guion_edit = btn("📥 Cargar guion actual")
guion_edit_box = code("Guion JSON editable", rows=25)
btn_guardar_guion_edit = btn("💾 Guardar guion editado", primary=True)
guion_edit_status = out("Estado", lines=2)

tab_e2 = col(
    W.HTML('''<div style="background:#0d2137;border-left:4px solid #2575fc;
        padding:10px;border-radius:6px;margin-bottom:12px;">
        <p style="color:#7eb8f7;margin:0;font-size:0.9em;">
        🎙️ <b>Requiere voz del concursante validada</b> (sección de arriba).<br>
        Los jueces usarán sus audios de plantilla (auto-transcritos).<br>
        Si no hay audio de juez, se aplica VoiceDesign fallback automático.
        </p></div>'''),
    row(e2_dlg_res, e2_dlg_asp),
    historia_box,
    row(model_id_e2, fast_mode_e2),
    row(btn_e2_regen_guion, btn_e2_actual, btn_e2),
    row(btn_e2_preview, btn_e2_continuar),
    e2_status,
    e2_preview_video,
    e2_video,
    L("### 🧩 Timeline de fragmentos — Etapa 2"),
    md("Cada fragmento muestra su estado y su clip. **🔄 Regenerar lipsync** rehace solo el clip LTX "
       "de ese fragmento (reutiliza su audio) y reensambla el video de la etapa."),
    row(btn_tl_e2, regen_tl_st_e2),
    _TICKS["e2"],
    accordion("🔄 Regenerar fragmento individual (E2)",
               row(etapa_sel_e2, frag_idx_n), nuevo_txt, btn_regen_frag, regen_frag_st, open=False),
    btn_ver_guion, guion_json_box,
    accordion("✏️ EDITAR GUION MANUALMENTE",
               md("Edita el JSON directamente. Cambia textos, emociones o duraciones.\n"
                  "Al guardar, pulsa **'⏯️ Generar Etapa con guion actual'** para usar "
                  "**este guion editado** (no se llama a la IA).\n"
                  "⚠ 'Ejecutar completa' genera un guion NUEVO (el anterior queda respaldado).\n"
                  "Solo se rehacen audio/video de los fragmentos cuyo texto cambió."),
               row(etapa_edit_sel, btn_cargar_guion_edit),
               guion_edit_box,
               row(btn_guardar_guion_edit, guion_edit_status), open=False),
)

# ═══════════════════════════════════════════════════════════════
# PESTAÑA: ETAPA 4 — DIÁLOGOS FINALES
# ═══════════════════════════════════════════════════════════════
e4_dlg_res = dd("📐 Resolución lipsync diálogos", LTX_RES_CHOICES, value=LTX_UI_CFG["dlg_res"])
e4_dlg_asp = dd("📏 Aspect ratio (diálogos)", LTX_ASPECT_CHOICES, value=LTX_UI_CFG["dlg_aspect"])
ctx_e4_box = text("Contexto para el guion (opcional) — historia del concursante / cómo fue su actuación",
                  rows=4,
                  placeholder="Ej: 'Perdió su trabajo, cuida a sus hijos sola, la música es su única salida... "
                              "cantó con la voz quebrada y el público se puso de pie...'")
model_id_e4 = combo("Modelo xKiro para guion", list(XKIRO_MODEL_OPTIONS.values()),
                   value=DEFAULT_XKIRO_TEXT_MODEL_ID)
fast_mode_e4 = chk("Fast Mode TTS")
btn_e4_regen_guion = btn("📝 Generar solo guion (sin TTS)")
btn_e4_actual = btn("⏯️ Generar Etapa 4 con guion actual", primary=True)
btn_e4 = btn("▶️ Ejecutar completa (guion NUEVO + TTS + video)")
btn_e4_preview = btn("🖼️ Preview con imágenes (audio + imagen, sin lipsync)")
btn_e4_continuar = btn("🎬 Continuar con lipsync (usa guion y audios del preview)", primary=True)
e4_status = out("Estado Etapa 4", lines=3)
e4_preview_video = video_w()
e4_video = video_w()

btn_tl_e4 = btn("🔄 Actualizar timeline E4")
regen_tl_st_e4 = out("Estado de regeneración (E4)", lines=2)
_TICKS["e4"] = _make_dialog_timeline("etapa4", regen_tl_st_e4)

etapa_sel_e4 = dd("Etapa", ["etapa2", "etapa4"], value="etapa4")
frag_idx_e4 = num("Índice fragmento (0-based)", value=0)
nuevo_txt_e4 = text("Nuevo texto (vacío=usar original)", rows=3)
btn_regen_frag_e4 = btn("🔄 Regenerar fragmento E4")
regen_frag_st_e4 = out("Estado", lines=2)

tab_e4 = col(
    W.HTML('''<div style="background:#0d2137;border-left:4px solid #6a11cb;
        padding:10px;border-radius:6px;margin-bottom:12px;">
        <p style="color:#b0b8ff;margin:0;font-size:0.9em;">
        🎙️ <b>Requiere voz del concursante validada</b> (sección de arriba).<br>
        En esta etapa hablan principalmente los jueces (≥70% del tiempo).<br>
        La misma referencia del concursante se usa si éste responde brevemente.
        </p></div>'''),
    row(e4_dlg_res, e4_dlg_asp),
    ctx_e4_box,
    row(model_id_e4, fast_mode_e4),
    row(btn_e4_regen_guion, btn_e4_actual, btn_e4),
    row(btn_e4_preview, btn_e4_continuar),
    e4_status,
    e4_preview_video,
    e4_video,
    L("### 🧩 Timeline de fragmentos — Etapa 4"),
    md("Cada fragmento muestra su estado y su clip. **🔄 Regenerar lipsync** rehace solo el clip LTX "
       "de ese fragmento (reutiliza su audio) y reensambla el video de la etapa."),
    row(btn_tl_e4, regen_tl_st_e4),
    _TICKS["e4"],
    accordion("🔄 Regenerar fragmento individual (E4)",
               row(etapa_sel_e4, frag_idx_e4), nuevo_txt_e4, btn_regen_frag_e4, regen_frag_st_e4,
               open=False),
)

# ═══════════════════════════════════════════════════════════════
# PESTAÑA: AUTOMATIZACIÓN
# ═══════════════════════════════════════════════════════════════
au_dlg_res = dd("📐 Resolución lipsync diálogos", LTX_RES_CHOICES, value=LTX_UI_CFG["dlg_res"])
au_dlg_asp = dd("📏 Aspect ratio (diálogos)", LTX_ASPECT_CHOICES, value=LTX_UI_CFG["dlg_aspect"])
au_far_res = dd("📐 Resolución clips lejanos", LTX_RES_CHOICES, value=LTX_UI_CFG["far_res"])
au_far_asp = dd("📏 Aspect ratio (lejanos)", LTX_ASPECT_CHOICES, value=LTX_UI_CFG["far_aspect"])
au_far_dur = dd("⏱️ Duración fragmento lejano", ["2s", "3s", "5s"],
               value=f"{int(LTX_UI_CFG['far_dur'])}s")
au_song_res = dd("📐 Resolución lipsync canción", LTX_RES_CHOICES, value=LTX_UI_CFG["song_res"])
au_song_asp = dd("📏 Aspect ratio (canción)", LTX_ASPECT_CHOICES, value=LTX_UI_CFG["song_aspect"])
auto_e2 = chk("🎙️ Etapa 2 (diálogos iniciales)", value=True)
auto_e3 = chk("🎵 Canción (Etapa 3)", value=True)
auto_e4 = chk("🏆 Etapa 4 (jueces finales)", value=True)
auto_modo_dialogo = radio("Modo de diálogos (E2/E4)", list(_MODOS_DIALOGO.keys()),
                          value=list(_MODOS_DIALOGO.keys())[0])
auto_modo_guion = radio("Guion de E2/E4", list(_MODOS_GUION.keys()),
                        value=list(_MODOS_GUION.keys())[0])
auto_ctx_e2 = text("📝 Contexto del guion — Etapa 2 (opcional)", rows=4,
                   placeholder="Ej: historia personal del concursante...")
auto_ctx_e4 = text("📝 Contexto del guion — Etapa 4 (opcional)", rows=4,
                   placeholder="Ej: la misma historia + cómo fue la actuación...")
auto_reconstruir_tl = chk("Reconstruir el timeline de la canción (si no, se conserva el que ya validaste)")
auto_render_final = chk("Renderizar VIDEO FINAL al terminar (solo con diálogos en modo Completo)")
btn_auto_todo = btn("🚀 Generar lo marcado", primary=True)
btn_auto_e2e4 = btn("🎙️ Solo Etapas 2 y 4 (juntas)")
btn_auto_cancion = btn("🎵 Solo canción")
auto_status = out("Progreso de la automatización", lines=10)
auto_video = video_w()

tab_auto = col(
    md("Marca qué etapas generar y pulsa **Generar lo marcado**. Si desmarcas una (o las dos de diálogos) "
       "esa etapa se omite; con solo «Canción» marcada se genera únicamente la canción. "
       "Cada etapa es independiente: si una falla se anota y se sigue con las demás. "
       "Orden: Etapa 2 → Canción → Etapa 4. Requiere voz validada (E2/E4) y canción guardada (Canción).\n\n"
       "💡 Para **validar primero y rehacer después**: modo «Solo preview con imágenes», revisa el timeline y "
       "luego «🎬 Continuar con lipsync» en cada etapa (reutiliza guion y audios)."),
    row(au_dlg_res, au_dlg_asp),
    row(au_far_res, au_far_asp, au_far_dur),
    row(au_song_res, au_song_asp),
    row(auto_e2, auto_e3, auto_e4),
    row(auto_modo_dialogo, auto_modo_guion),
    row(auto_ctx_e2, auto_ctx_e4),
    md("ℹ️ Los contextos solo se aplican cuando se **escribe un guion nuevo**: elige "
       "«Generar guion NUEVO» (con «Reutilizar» y un guion ya existente no se vuelve a escribir)."),
    row(auto_reconstruir_tl, auto_render_final),
    row(btn_auto_todo, btn_auto_e2e4, btn_auto_cancion),
    auto_status,
    auto_video,
)

# ═══════════════════════════════════════════════════════════════
# PESTAÑAS: RENDER FINAL · UTILIDADES · CONSOLA
# ═══════════════════════════════════════════════════════════════
etapa2_on = chk("Incluir Etapa 2 (diálogos iniciales)", value=True)
etapa4_on = chk("Incluir Etapa 4 (jueces finales)", value=True)
btn_final = btn("🏁 Renderizar VIDEO FINAL", primary=True)
final_status = out("Estado", lines=2)
final_video = video_w()
tab_final = col(
    row(etapa2_on, md("**Etapa 3: siempre incluida**"), etapa4_on),
    btn_final, final_status, final_video,
)

btn_estado = btn("📋 Ver estado completo")
btn_dataset = btn("☁️ Publicar → Kaggle Dataset")
util_status = out("Info", lines=10)
tab_util = col(row(btn_estado, btn_dataset), util_status)

logs_box = out("Logs", lines=28)
set_value(logs_box, tail_log())
tab_logs = col(logs_box)

# ═══════════════════════════════════════════════════════════════
# ENSAMBLADO DE LA APP
# ═══════════════════════════════════════════════════════════════
_main_tabs = tabs(
    ("🔄 REANUDAR VIDEO EXISTENTE", tab_reanudar),
    ("📂 Assets de Plantilla (Jueces independientes)", tab_assets),
    ("🖼️ ETAPA 1 — Imágenes A→G (Granular + Upload)", tab_e1),
    ("⬇️ Modelos LTX (Wan2GP)", tab_ltx),
    ("🎙️ VOZ DEL CONCURSANTE — Configuración (requerida para Etapas 2 y 4)", tab_voz),
    ("🎵 ETAPA 3 — Canción con Lipsync", tab_e3),
    ("🎙️ ETAPA 2 — Diálogos iniciales", tab_e2),
    ("🏆 ETAPA 4 — Diálogos finales de los jueces", tab_e4),
    ("🚀 AUTOMATIZACIÓN — generar varias etapas de una vez", tab_auto),
    ("🎞️ RENDER FINAL", tab_final),
    ("🛠️ Utilidades", tab_util),
    ("📟 Consola (run.log)", tab_logs),
)

demo = col(
    inject_css(),
    L("🎤 Sistema de Audiciones",
      "Generación granular · Upload manual · Voz clonada consistente · "
      "LTX-2.5 Wan2GP · Reanudación automática", kind="gt-title"),
    md("---"),
    row(_tpl_top, _demo_top),
    row(status_main, video_dir_box),
    _main_tabs,
)

# ═══════════════════════════════════════════════════════════════
# WIRING — TODOS LOS EVENTOS
# ═══════════════════════════════════════════════════════════════

# ── Carga inicial (equivale al evento load de la página) ─────
def _initial_load():
    try:
        prog, gal, sel, ruta, ch, tpl_pair = ui_initial_load()
        set_value(progreso_box, prog)
        progreso_gallery.refresh(gal)
        set_value(video_activo_label, os.path.basename(sel) if sel else "Ninguno")
        set_value(ruta_label, ruta)
        _vid_refresh((ch, sel))
        _tpl_refresh(tpl_pair)
        e1_live_gallery.refresh(_e1_gal_items())
        for t in _TICKS.values():
            t.refresh()
    except Exception as e:
        set_value(progreso_box, f"❌ {e}")

def _bump_ticks(*keys):
    def _f():
        for k in keys:
            t = _TICKS.get(k)
            if t is not None:
                t.refresh()
    return _f

def _after_voice():
    set_value(voice_state_box, ui_show_voice_state())
    _after_progreso()

# ── Reanudación ────────────────────────────────────────────────
bind(btn_cargar,
     lambda: ui_cargar_video_seleccionado(_vid_val()),
     outputs=[progreso_box, progreso_gallery, video_activo_label, ruta_label],
     after=[lambda: _tpl_refresh(), _after_progreso, _bump_ticks("e2", "e3", "e4", "c5s")])
bind(btn_refprog, ui_refrescar_progreso, outputs=[progreso_box, progreso_gallery])
bind(btn_listar, lambda: _vid_refresh(ui_listar_videos()))
bind(btn_abrir, lambda: _CUR_VP_DIR or "", outputs=[ruta_label])

# ── Plantillas ─────────────────────────────────────────────────
bind(btn_refresh_tpl, lambda: _tpl_refresh())
_TPL_PAIR = {"v": None}
def _on_crear_tpl():
    r = ui_crear_plantilla(new_tpl_box.value, new_tpl_style.value)
    if isinstance(r, tuple):
        msg, pair = r
        _TPL_PAIR["v"] = pair
        return msg
    return r
bind(btn_crear_tpl, _on_crear_tpl, outputs=[status_main],
     after=[lambda: (_tpl_refresh(_TPL_PAIR["v"]) if _TPL_PAIR["v"] else None)])
def _on_assets():
    lv = [upload_paths(_LV_UP[(j, s)]) or None
          for j in range(1, 5) for s in ("a", "g", "d")]
    return ui_subir_assets_juez_independiente(
        _tpl_val(),
        upload_first(_J_IMG[1]), upload_paths(_J_AUD[1]) or None,
        upload_first(_J_IMG[2]), upload_paths(_J_AUD[2]) or None,
        upload_first(_J_IMG[3]), upload_paths(_J_AUD[3]) or None,
        upload_first(_J_IMG[4]), upload_paths(_J_AUD[4]) or None,
        upload_first(esc_cercano), upload_paths(escs_lejanos) or None,
        upload_paths(reac1) or None, upload_paths(reac2) or None,
        *lv, upload_first(esc_closeup))
bind(btn_assets, _on_assets, outputs=[assets_status])
bind(btn_transcribe_judges, lambda: ui_transcribe_judges(_tpl_val()),
     outputs=[assets_status])

# ── Nuevo video ────────────────────────────────────────────────
def _on_nuevo_video():
    r = ui_nuevo_video(_tpl_val(), personaje.value)
    if isinstance(r, tuple) and len(r) == 3:
        msg, vdir, pair = r
        _TPL_PAIR["v"] = pair
        return msg, vdir
    msg, vdir = r
    return msg, vdir
bind(btn_nuevo_video, _on_nuevo_video, outputs=[status_main, video_dir_box],
     after=[lambda: (_tpl_refresh(_TPL_PAIR["v"]) if _TPL_PAIR["v"] else None),
            _after_scan])

# ── LTX ────────────────────────────────────────────────────────
bind(btn_ltx_dl, lambda: ui_descargar_ltx(ltx_preset_dd.value), outputs=[ltx_status])
bind(btn_ltx_check, ui_probar_entorno_ltx, outputs=[ltx_check_status])
ltx_engine_rd.observe(lambda _c: set_value(ltx_engine_msg, ltx_engine_set(ltx_engine_rd.value)),
                      names="value")

# ── Motores de imagen ──────────────────────────────────────────
img_engine_rd.observe(lambda _c: set_value(img_engine_msg, img_engine_set(img_engine_rd.value)),
                       names="value")
img_res_rd.observe(lambda _c: set_value(img_engine_msg, img_res_set(img_res_rd.value)),
                   names="value")
img_speed_rd.observe(lambda _c: set_value(img_engine_msg, img_speed_set(img_speed_rd.value)),
                     names="value")

# ── ETAPA 1 GRANULAR ───────────────────────────────────────────
def _e1_params():
    return (personaje.value, p_reemplazar.value, int(edad.value or 0),
            vestuario.value, planos.value)

for _k in _E1_KEYS:
    def _mk_paso(key):
        def _fn():
            pj, pr, ed, vs, pl = _e1_params()
            return ui_etapa1_paso(key, upload_first(_E1_UPLOAD[key]),
                                  pj, pr, ed, vs, pl)
        return _fn
    bind(_E1_BTN[_k], _mk_paso(_k),
         outputs=[_E1_STATUS[_k], _E1_PREV[_k]],
         after=[_after_progreso, lambda: e1_live_gallery.refresh(_e1_gal_items())])
    if _k in ("A", "B", "C", "D", "E"):
        def _mk_cont(key):
            def _fn():
                pj, pr, ed, vs, pl = _e1_params()
                return ui_etapa1_continuar_desde(key, pj, pr, ed, vs, pl)
            return _fn
        bind(_E1_CONT[_k], _mk_cont(_k), outputs=[e1_status],
             after=[_after_progreso, lambda: e1_live_gallery.refresh(_e1_gal_items())])

def _e1_regen_sel():
    pj, pr, ed, vs, pl = _e1_params()
    return ui_etapa1_paso(e1_sel_key.value, None, pj, pr, ed, vs, pl)[0]
bind(btn_e1_regen, _e1_regen_sel, outputs=[e1_regen_status],
     after=[_after_progreso, lambda: e1_live_gallery.refresh(_e1_gal_items())])

e1_a_on.observe(lambda _c: set_value(e1_a_msg, e1_prompt_a_set(e1_a_on.value, e1_a_txt.value)),
                names="value")
e1_a_txt.observe(lambda _c: set_value(e1_a_msg, e1_prompt_a_set(e1_a_on.value, e1_a_txt.value)),
                names="value")
bind(btn_e1_a_load,
     lambda: e1_prompt_a_cargar(personaje.value, int(edad.value or 0), vestuario.value),
     outputs=[e1_a_txt])

def _e1_todo_fn():
    pj, pr, ed, vs, pl = _e1_params()
    return ui_etapa1_todo(pj, pr, ed, vs, pl,
                          dq.value, eq.value, mq.value,
                          int(stA.value), int(stE.value), float(cfg_v.value), int(seed_v.value or -1))
bind(btn_e1_todo, _e1_todo_fn, outputs=[e1_status, e1_gallery],
     after=[_after_progreso, lambda: e1_live_gallery.refresh(_e1_gal_items())])

# ── VOZ DEL CONCURSANTE ────────────────────────────────────────
bind(btn_show_voice_state, ui_show_voice_state, outputs=[voice_state_box])
bind(btn_voice_state_refresh, ui_show_voice_state, outputs=[voice_state_box])

def _on_process_contestant():
    msg, texto, idioma, ok = ui_upload_contestant_audio(upload_first(contestant_audio_upload))
    btn_gen_clone_preview.disabled = not ok
    return msg, texto, idioma
bind(btn_process_contestant, _on_process_contestant,
     outputs=[contestant_upload_status, contestant_transcription_box, contestant_lang_box],
     after=[lambda: set_value(voice_state_box, ui_show_voice_state())])

def _on_clone_preview():
    msg, wav = ui_generate_clone_preview(contestant_transcription_box.value,
                                         preview_text_clone.value)
    return msg, wav
bind(btn_gen_clone_preview, _on_clone_preview,
     outputs=[clone_preview_status, clone_preview_audio])
bind(btn_validate_clone, lambda: ui_validate_contestant_voice(),
     outputs=[voice_validation_final_box], after=[_after_voice])

def _on_design_preview():
    msg, wav = ui_generate_design_preview(design_instruct_box.value, preview_text_design.value)
    return msg, wav
bind(btn_gen_design_preview, _on_design_preview,
     outputs=[design_preview_status, design_preview_audio])

def _on_adopt_design():
    msg, ok = ui_adopt_design_as_ref(design_instruct_box.value)
    btn_validate_final.disabled = False
    return msg
bind(btn_adopt_design, _on_adopt_design, outputs=[design_preview_status],
     after=[lambda: set_value(voice_validation_final_box, ui_validate_contestant_voice()),
            _after_voice])
bind(btn_validate_final, lambda: ui_validate_contestant_voice(),
     outputs=[voice_validation_final_box], after=[_after_voice])

# ── Selectores LTX (resolución/duración): sincronizados ────────
def _ltx_sync(key, widgets):
    def _on(w_src):
        v = w_src["new"] if isinstance(w_src, dict) else w_src
        if v in (None, ""):
            return
        try:
            ltx_cfg_set(key, v)
        except Exception:
            pass
        for w in widgets:
            if w is not w_src.owner and w.value != v:
                w.value = v
    for w in widgets:
        w.observe(lambda ch, _src=w: _on({"new": ch["new"], "owner": _src}), names="value")

_LTX_MIR = {
    "far_res":    [far_res_dd, au_far_res],
    "far_aspect": [far_aspect_dd, au_far_asp],
    "far_dur":    [far_dur_dd, au_far_dur],
    "song_res":   [song_res_dd, au_song_res],
    "song_aspect": [song_aspect_dd, au_song_asp],
    "dlg_res":    [e2_dlg_res, e4_dlg_res, au_dlg_res],
    "dlg_aspect": [e2_dlg_asp, e4_dlg_asp, au_dlg_asp],
}
for _k, _cs in _LTX_MIR.items():
    _ltx_sync(_k, _cs)

# ── ETAPA 3 GRANULAR ───────────────────────────────────────────
bind(btn_song, lambda: ui_subir_cancion(upload_first(song_file)), outputs=[song_status])

def _after_5s():
    _after_progreso()
    _TICKS["c5s"].refresh()

for _b, _k in ((btn_gen5s_E, "E"), (btn_gen5s_F, "F"), (btn_gen5s_G, "G")):
    bind(_b, lambda k=_k: ui_gen_5s_individual(k, personaje.value, seed_5s.value),
         outputs=[clips5s_status, clips5s_gallery], after=[_after_5s])
bind(btn_gen5s_all, lambda: ui_gen_5s_todos(personaje.value, seed_5s.value),
     outputs=[clips5s_status, clips5s_gallery], after=[_after_5s])
for _b, _k in ((btn_gen5s_Ex, "E"), (btn_gen5s_Fx, "F"), (btn_gen5s_Gx, "G")):
    bind(_b, lambda k=_k: _make_gen5s_extra_fn(k)(personaje.value, seed_5s.value),
         outputs=[clips5s_status, clips5s_gallery],
         after=[_after_5s])

def _on_regen5s():
    msg, new = ui_regen_5s(_tpl_val(), personaje.value, clip_path_in.value, seed_regen5s.value)
    return msg, new
bind(btn_regen5s, _on_regen5s, outputs=[regen5s_status, clip_path_in],
     after=[_bump_ticks("c5s")])
bind(btn_list5s, lambda: _TICKS["c5s"].refresh())
def _on_add5s():
    return ui_agregar_clip5s(add5s_key.value, upload_first(add5s_file))
bind(btn_add5s, _on_add5s, outputs=[clips5s_st2], after=[_bump_ticks("c5s")])
bind(btn_tl, lambda: ui_build_tl(_tpl_val(), personaje.value, _UI_INTRO_S["v"]),
     outputs=[tl_status, tl_html],
     after=[_after_progreso, _bump_ticks("e3")])
bind(btn_render3, lambda: ui_renderizar_cancion(_tpl_val(), personaje.value),
     outputs=[e3_status, e3_video],
     after=[_after_progreso, _bump_ticks("e3")])
intro_seconds.observe(lambda _c: _UI_INTRO_S.update(v=float(intro_seconds.value or 30)),
                       names="value")

# ── ETAPA 2 ────────────────────────────────────────────────────
_e2_after = [_after_progreso, _bump_ticks("e2")]
bind(btn_e2,
     lambda: ui_etapa2(_tpl_val(), personaje.value, historia_box.value,
                       model_id_e2.value, fast_mode_e2.value),
     outputs=[e2_status, e2_video], after=_e2_after)
def _on_e2_guion():
    msg, data, et = ui_generar_solo_guion("etapa2", _tpl_val(), personaje.value,
                                          historia_box.value, model_id_e2.value)
    return msg, data, et
bind(btn_e2_regen_guion, _on_e2_guion,
     outputs=[e2_status, guion_edit_box, etapa_edit_sel], after=[_bump_ticks("e2")])
bind(btn_e2_actual,
     lambda: ui_etapa2_guion_actual(_tpl_val(), personaje.value, historia_box.value,
                                    model_id_e2.value, fast_mode_e2.value),
     outputs=[e2_status, e2_video], after=_e2_after)
bind(btn_e2_preview,
     lambda: ui_etapa2_preview(_tpl_val(), personaje.value, historia_box.value,
                               model_id_e2.value, fast_mode_e2.value),
     outputs=[e2_status, e2_preview_video], after=_e2_after)
bind(btn_e2_continuar,
     lambda: ui_etapa2_guion_actual(_tpl_val(), personaje.value, historia_box.value,
                                    model_id_e2.value, fast_mode_e2.value),
     outputs=[e2_status, e2_video], after=_e2_after)
bind(btn_regen_frag,
     lambda: ui_regen_frag(_tpl_val(), personaje.value, etapa_sel_e2.value,
                           int(frag_idx_n.value or 0), nuevo_txt.value),
     outputs=[regen_frag_st], after=[_bump_ticks("e2", "e4")])
bind(btn_ver_guion, ui_ver_guion_json, outputs=[guion_json_box])
bind(btn_cargar_guion_edit,
     lambda: json.dumps(_get_vp().estado.get(etapa_edit_sel.value, {}).get("guion_json", {}),
                        ensure_ascii=False, indent=2),
     outputs=[guion_edit_box])
bind(btn_guardar_guion_edit,
     lambda: ui_guardar_guion_editado(etapa_edit_sel.value, guion_edit_box.value),
     outputs=[guion_edit_status])
bind(btn_tl_e2, _bump_ticks("e2"))

# ── ETAPA 4 ────────────────────────────────────────────────────
_e4_after = [_after_progreso, _bump_ticks("e4")]
bind(btn_e4,
     lambda: ui_etapa4(_tpl_val(), personaje.value, model_id_e4.value, fast_mode_e4.value),
     outputs=[e4_status, e4_video], after=_e4_after)
def _on_e4_guion():
    msg, data, et = ui_generar_solo_guion("etapa4", _tpl_val(), personaje.value, "",
                                          model_id_e4.value)
    return msg, data, et
bind(btn_e4_regen_guion, _on_e4_guion,
     outputs=[e4_status, guion_edit_box, etapa_edit_sel], after=[_bump_ticks("e4")])
bind(btn_e4_actual,
     lambda: ui_etapa4_guion_actual(_tpl_val(), personaje.value, model_id_e4.value, fast_mode_e4.value),
     outputs=[e4_status, e4_video], after=_e4_after)
bind(btn_e4_preview,
     lambda: ui_etapa4_preview(_tpl_val(), personaje.value, model_id_e4.value, fast_mode_e4.value),
     outputs=[e4_status, e4_preview_video], after=_e4_after)
bind(btn_e4_continuar,
     lambda: ui_etapa4_guion_actual(_tpl_val(), personaje.value, model_id_e4.value, fast_mode_e4.value),
     outputs=[e4_status, e4_video], after=_e4_after)
bind(btn_regen_frag_e4,
     lambda: ui_regen_frag(_tpl_val(), personaje.value, etapa_sel_e4.value,
                           int(frag_idx_e4.value or 0), nuevo_txt_e4.value),
     outputs=[regen_frag_st_e4], after=[_bump_ticks("e2", "e4")])
bind(btn_tl_e4, _bump_ticks("e4"))
bind(btn_tl_frag, _bump_ticks("e3"))

# ── RENDER FINAL ───────────────────────────────────────────────
bind(btn_final,
     lambda: ui_render_final(_tpl_val(), etapa2_on.value, etapa4_on.value),
     outputs=[final_status, final_video], after=[_after_progreso])

# ── UTILIDADES ─────────────────────────────────────────────────
bind(btn_estado, ui_ver_estado, outputs=[util_status])
bind(btn_dataset, ui_publicar_dataset, outputs=[util_status])

# ── AUTOMATIZACIÓN ─────────────────────────────────────────────
def _auto_after():
    _after_progreso()
    for t in _TICKS.values():
        t.refresh()

def _on_auto_todo():
    yield from ui_automatizar(
        _tpl_val(), personaje.value, historia_box.value,
        model_id_e2.value, model_id_e4.value, fast_mode_e2.value, fast_mode_e4.value,
        auto_e2.value, auto_e3.value, auto_e4.value,
        auto_modo_dialogo.value, auto_modo_guion.value,
        auto_reconstruir_tl.value, auto_render_final.value)
bind(btn_auto_todo, _on_auto_todo, outputs=[auto_status, auto_video], after=[_auto_after])

def _on_auto_e2e4():
    yield from ui_auto_e2_e4(
        _tpl_val(), personaje.value, historia_box.value,
        model_id_e2.value, model_id_e4.value, fast_mode_e2.value, fast_mode_e4.value,
        auto_modo_dialogo.value, auto_modo_guion.value, auto_render_final.value)
bind(btn_auto_e2e4, _on_auto_e2e4, outputs=[auto_status, auto_video], after=[_auto_after])

def _on_auto_cancion():
    yield from ui_auto_solo_cancion(_tpl_val(), personaje.value, auto_reconstruir_tl.value)
bind(btn_auto_cancion, _on_auto_cancion, outputs=[auto_status, auto_video], after=[_auto_after])

# ── Contextos de guion (E4 y Automatización) ───────────────────
ctx_e4_box.observe(lambda _c: _ctx_setter("e4_ui")(ctx_e4_box.value), names="value")
auto_ctx_e2.observe(lambda _c: _ctx_setter("e2_auto")(auto_ctx_e2.value), names="value")
auto_ctx_e4.observe(lambda _c: _ctx_setter("e4_auto")(auto_ctx_e4.value), names="value")

# ── Logs (auto-refresco cada 2.5 s) ────────────────────────────
auto_refresh(2.5, lambda: tail_log(12000), logs_box, key="run_log")

# ═══════════════════════════════════════════════════════════════
# MOSTRAR LA UI DENTRO DEL NOTEBOOK
# ═══════════════════════════════════════════════════════════════
_initial_load()
display(demo)
_UI_DISPLAYED = True
