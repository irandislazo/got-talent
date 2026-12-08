# CELDA 44 (proyecto) — Reacciones de jueces GENERADAS dentro de la automatización (Etapa 3).
# Código NUEVO y aislado: no toca el timeline ni el lipsync. Los clips se guardan en las MISMAS carpetas de
# plantilla que los subidos a mano (reacciones_primera/segunda_mitad y reacciones_lavoz/juez_N/<estado>),
# con prefijo "gen_", así que el armado del timeline funciona exactamente igual.
# Datos de cada clip (imagen origen, prompt) en <plantilla>/video/reacciones_gen/manifest.json → permite regenerar.
import random as _rg_random
import tempfile as _rg_tf

RG_PROMPT_GT = ("La persona mantiene tranquila y relajada mirando hacia el frente todo el tiempo con expresion de "
                "emocion y asombro mientras sonrriendo a gusto, sin dialogos, ")
RG_PROMPT_LV_GIRANDO = ("Couch escuchando con mucha atención , El Couch pulza la esfera roja  grande  que esta delante de \n"
                        "el en el centro de la silla y la silla comienza a girar a la isquierda  lentamente, la esfera \n"
                        "lo preciona con la mano isquierda. Ningun  sonidos de fond. que quede todo natural y realista.\n"
                        "El Couch nunca mira  a la camara.Sin dialogos .\n")
RG_PROMPT_LV_ANTES = ("La persona mantiene tranquila y relajada mirando hacia el frente todo el tiempo con expresion de "
                      "tranquilidad esta decidiendo si le gusta La Cancion que escucha, sin dialogos,")
RG_PROMPT_LV_GIRADO = RG_PROMPT_GT

def _rg_base(tpl_slug):
    return cargar_plantilla(tpl_slug)["_base_dir"]

def _rg_dir(base):
    d = os.path.join(base, "video", "reacciones_gen"); os.makedirs(os.path.join(d, "src"), exist_ok=True); return d

def _rg_man_load(base):
    p = os.path.join(_rg_dir(base), "manifest.json")
    try: return json.load(open(p, encoding="utf-8"))
    except Exception: return {"clips": []}

def _rg_man_save(base, man):
    p = os.path.join(_rg_dir(base), "manifest.json")
    json.dump(man, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

def _rg_out_dir(base, tipo, juez):
    if tipo == "gt_m1": return os.path.join(base, PLANTILLA_SUBDIRS["reacciones_primera_mitad"])
    if tipo == "gt_m2": return os.path.join(base, PLANTILLA_SUBDIRS["reacciones_segunda_mitad"])
    est = tipo.split("_", 1)[1]   # lv_antes / lv_girando / lv_girado
    return os.path.join(base, PLANTILLA_SUBDIRS["reacciones_lavoz"], f"juez_{juez}", est)

def _rg_src(base, name, upload, fallback=None):
    """Guarda la imagen subida como fuente persistente; sin subida usa la guardada (o el fallback)."""
    dst = os.path.join(_rg_dir(base), "src", name + ".png")
    f = upload if isinstance(upload, str) else getattr(upload, "name", None) if upload is not None else None
    if f and os.path.exists(f):
        from PIL import Image as _I
        _I.open(f).convert("RGB").save(dst)
    if os.path.exists(dst): return dst
    if fallback and os.path.exists(fallback): return fallback
    return None

_RG_CFG = {}   # res / aspect / dur elegidos en el panel (se aplican solo mientras se genera una reacción)

def _rg_gen_one(img, prompt, out_mp4):
    """Genera 1 clip en temporal y solo si sale bien reemplaza out_mp4 (si falla se conserva el anterior)."""
    try: vp = _get_vp()
    except Exception: vp = None
    tmpd = _rg_tf.mkdtemp(prefix="reacgen_")
    # generar_clip_5s lee LTX_UI_CFG["far_*"]: se cambian temporalmente (sin tocar FAR_CLIP_DUR_S del timeline) y se restauran.
    keys = {"far_res": _RG_CFG.get("res"), "far_aspect": _RG_CFG.get("aspect"),
            "far_dur": float(re.sub(r"[^0-9.]", "", str(_RG_CFG.get("dur", "5s"))) or 5.0) if _RG_CFG.get("dur") else None}
    old = {k: LTX_UI_CFG.get(k) for k in keys}
    try:
        for k, v in keys.items():
            if v is not None: LTX_UI_CFG[k] = v
        tmp = os.path.join(tmpd, "r.mp4")
        generar_clip_5s(vp, img, prompt, tmp, _LTX_PATHS, seed=_rg_random.randint(1, 2**31 - 1),
                        fps=_CLIP5_FPS, width=_CLIP5_W, height=_CLIP5_H)
        if not os.path.exists(tmp) or os.path.getsize(tmp) < 10000:
            raise RuntimeError("clip no válido")
        os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
        shutil.move(tmp, out_mp4)
    finally:
        LTX_UI_CFG.update(old)
        shutil.rmtree(tmpd, ignore_errors=True)

def _rg_run(base, jobs):
    """jobs: lista de (tipo, juez, n, img, prompt). Reemplaza los gen_ anteriores de ese tipo/juez."""
    man = _rg_man_load(base); ok = fail = 0; errs = []
    for tipo, j, n, img, prompt in jobs:
        if not img: errs.append(f"J{j} {tipo}: falta imagen"); continue
        if not (prompt or "").strip(): errs.append(f"J{j} {tipo}: prompt vacío"); continue
        od = _rg_out_dir(base, tipo, j)
        keep = []; bad = 0
        for k in range(1, int(n) + 1):
            out = os.path.join(od, f"gen_j{j}_{tipo}_{k:02d}.mp4")
            try:
                _rg_gen_one(img, prompt, out); ok += 1; keep.append(out)
                man["clips"] = [c for c in man["clips"] if c["path"] != out] + [
                    {"path": out, "juez": j, "tipo": tipo, "src": img, "prompt": prompt}]
                _rg_man_save(base, man)
                log(f"[REAC GEN] ✅ {os.path.basename(out)}")
            except Exception as e:
                fail += 1; bad += 1; errs.append(f"J{j} {tipo} #{k}: {e}"); log(f"[REAC GEN] ❌ {out}: {e}")
        if not bad:   # limpia sobrantes de una tanda anterior más larga
            for c in list(man["clips"]):
                if c["juez"] == j and c["tipo"] == tipo and c["path"] not in keep:
                    try: os.remove(c["path"])
                    except Exception: pass
                    man["clips"].remove(c)
    _rg_man_save(base, man)
    return f"{'✅' if not errs else '⚠️'} {ok} clips generados, {len(errs)} problema(s)." + \
           ("\n" + "\n".join(errs[:6]) if errs else "")

def _rg_prep(tpl):
    if not tpl: raise RuntimeError("Selecciona una plantilla.")
    if not _LTX_PATHS: raise RuntimeError("Descarga/inicializa LTX primero (pestaña Modelos LTX).")
    return _rg_base(tpl)

def _rg_gt_jobs(base, imgs, prompts, n, juezes):
    jobs = []
    for j in juezes:
        src = _rg_src(base, f"gt_juez_{j}", imgs[j - 1], os.path.join(base, PLANTILLA_SUBDIRS["jueces_imagenes"], f"juez_{j}.png"))
        n1 = (int(n) + 1) // 2; n2 = int(n) - n1
        jobs += [("gt_m1", j, n1, src, prompts[j - 1]), ("gt_m2", j, n2, src, prompts[j - 1])]
    return jobs

def _rg_lv_jobs(base, ia, id_, pa, pg, pd, na, ng, nd, juezes):
    jobs = []
    for j in juezes:
        sa = _rg_src(base, f"lv_antes_{j}", ia[j - 1]); sd = _rg_src(base, f"lv_girado_{j}", id_[j - 1])
        jobs += [("lv_antes", j, na, sa, pa[j - 1]), ("lv_girando", j, ng, sa, pg[j - 1]), ("lv_girado", j, nd, sd, pd[j - 1])]
    return jobs

def _rg_exec(fn):
    if not _GPU_LOCK.acquire(blocking=False): return _BUSY_MSG
    try: return fn()
    except Exception as e:
        import traceback; log(f"[REAC GEN] ❌ {e}\n{traceback.format_exc()[-800:]}"); return f"❌ {e}"
    finally: _GPU_LOCK.release()

def _rg_regen(tpl, paths):
    def _f():
        base = _rg_prep(tpl); man = _rg_man_load(base); by = {c["path"]: c for c in man["clips"]}
        n_ok = 0; errs = []
        for p in paths:
            c = by.get(p)
            if not c: errs.append(f"{os.path.basename(p)}: sin datos de generación (es un clip subido)"); continue
            try: _rg_gen_one(c["src"], c["prompt"], p); n_ok += 1
            except Exception as e: errs.append(f"{os.path.basename(p)}: {e} (se conserva el anterior)")
        return f"{'✅' if not errs else '⚠️'} {n_ok} regenerado(s)." + ("\n" + "\n".join(errs[:6]) if errs else "")
    return _rg_exec(_f)

def _rg_list(tpl):
    try: base = _rg_base(tpl)
    except Exception: return []
    out = []
    for c in _rg_man_load(base)["clips"]:
        if os.path.exists(c["path"]): out.append(c)
    order = {"gt_m1": 0, "gt_m2": 1, "lv_antes": 2, "lv_girando": 3, "lv_girado": 4}
    return sorted(out, key=lambda c: (c["juez"], order.get(c["tipo"], 9), c["path"]))

_RG_LBL = {"gt_m1": "mitad 1", "gt_m2": "mitad 2", "lv_antes": "antes", "lv_girando": "girando", "lv_girado": "girado"}

def _rg_estilo(tpl):
    try: return "La Voz" if cargar_plantilla(tpl).get("estilo") == "la_voz" else "Got Talent"
    except Exception: return "Got Talent"

def build_reacciones_gen_ui(tpl_dd, tick_e3=None):
    """Se llama dentro del nui.Blocks (pestaña Etapa 3). Crea componentes pequeños y cablea sus eventos."""
    with nui.Accordion("😮 Reacciones de jueces — generar con LTX (alternativa a subirlas)", open=False):
        nui.Markdown("Genera clips 5 s por juez; se guardan en la plantilla igual que los subidos y el timeline los usa sin cambios. "
                    "Cada tanda **reemplaza** los clips «gen_» anteriores de ese juez/tipo (los que subiste no se tocan).")
        with nui.Row():
            d_res = nui.Dropdown(label="📐 Resolución reacciones", choices=list(LTX_RES_CHOICES) + [r for r in ("768p", "1080p") if r not in LTX_RES_CHOICES], value=LTX_UI_CFG["far_res"])
            d_asp = nui.Dropdown(label="📏 Aspect ratio (reacciones)", choices=LTX_ASPECT_CHOICES, value=LTX_UI_CFG["far_aspect"],
                                info="Auto sigue la imagen de referencia. Solo aplica si eliges 1080p/768p/720p/540p/480p.")
            d_dur = nui.Dropdown(label="⏱️ Duración de cada reacción", choices=["2s", "3s", "5s"], value=f"{int(LTX_UI_CFG['far_dur'])}s")
        _RG_CFG.update(res=d_res.value, aspect=d_asp.value, dur=d_dur.value)
        d_res.change(lambda v: _RG_CFG.update(res=v), [d_res], [])
        d_asp.change(lambda v: _RG_CFG.update(aspect=v), [d_asp], [])
        d_dur.change(lambda v: _RG_CFG.update(dur=v), [d_dur], [])
        modo = nui.Radio(["Got Talent", "La Voz"], value="Got Talent", label="Tipo de plantilla (se ajusta solo al elegirla)")
        tick = nui.State(0)
        # ── Got Talent ──
        with nui.Group(visible=True) as g_gt:
            n_gt = nui.Slider(2, 12, value=6, step=2, label="Reacciones por juez (mitad en 1ª mitad, mitad en 2ª)")
            gt_img, gt_pr = [], []
            with nui.Row():
                for j in range(1, 5):
                    with nui.Column(min_width=120):
                        gt_img.append(nui.Image(label=f"Juez {j}", type="filepath", height=110, sources=["upload"]))
                        gt_pr.append(nui.Textbox(value=RG_PROMPT_GT, lines=3, max_lines=3, show_label=False, container=False))
            with nui.Row():
                gt_b = [nui.Button(f"▶️ J{j}", size="sm") for j in range(1, 5)]
                gt_all = nui.Button("🚀 Generar todos (Got Talent)", variant="primary", size="sm")
        # ── La Voz ──
        with nui.Group(visible=False) as g_lv:
            with nui.Row():
                n_a = nui.Slider(1, 8, value=3, step=1, label="Antes de girarse / juez")
                n_g = nui.Slider(1, 8, value=4, step=1, label="Girándose / juez")
                n_d = nui.Slider(1, 8, value=3, step=1, label="Ya girado / juez")
            lv_ia, lv_id, lv_pa, lv_pg, lv_pd = [], [], [], [], []
            with nui.Row():
                for j in range(1, 5):
                    with nui.Column(min_width=140):
                        nui.Markdown(f"**Juez {j}**")
                        with nui.Row():
                            lv_ia.append(nui.Image(label="Antes", type="filepath", height=90, sources=["upload"]))
                            lv_id.append(nui.Image(label="Girado", type="filepath", height=90, sources=["upload"]))
                        lv_pa.append(nui.Textbox(value=RG_PROMPT_LV_ANTES, lines=2, max_lines=2, label="Prompt antes", container=True))
                        lv_pg.append(nui.Textbox(value=RG_PROMPT_LV_GIRANDO, lines=2, max_lines=2, label="Prompt girando"))
                        lv_pd.append(nui.Textbox(value=RG_PROMPT_LV_GIRADO, lines=2, max_lines=2, label="Prompt girado"))
            with nui.Row():
                lv_b = [nui.Button(f"▶️ J{j}", size="sm") for j in range(1, 5)]
                lv_all = nui.Button("🚀 Generar todos (La Voz)", variant="primary", size="sm")
        status = nui.Textbox(label="Estado reacciones generadas", interactive=False, lines=2)

        # ── Lista: ver / regenerar uno o varios ──
        nui.Markdown("**Clips generados** — marca varios y regenera, o usa 🔄 en cada uno.")
        btn_ref = nui.Button("🔄 Actualizar lista", size="sm")
        sel = nui.CheckboxGroup(label="Seleccionados", choices=[], value=[])
        with nui.Row():
            b_sel = nui.Button("🔁 Regenerar seleccionados", size="sm", variant="secondary")
            b_selall = nui.Button("☑️ Marcar todos", size="sm")

        @nui.render(inputs=[tick, tpl_dd])
        def _panel(_t, tpl):
            rows = _rg_list(tpl)
            if not rows: nui.Markdown("_Aún no hay reacciones generadas._"); return
            for k in range(0, len(rows), 4):
                with nui.Row():
                    for c in rows[k:k + 4]:
                        with nui.Column(min_width=150):
                            nui.Video(value=c["path"], height=100, interactive=False, show_label=False)
                            nui.Markdown(f"J{c['juez']} · {_RG_LBL.get(c['tipo'], c['tipo'])} · {os.path.basename(c['path'])[-9:-4]}")
                            b = nui.Button("🔄", size="sm")
                            b.click(lambda t, _p=c["path"]: _rg_regen(t, [_p]), [tpl_dd], [status])

        def _choices(tpl):
            ch = [(f"J{c['juez']} {_RG_LBL.get(c['tipo'], '')} {os.path.basename(c['path'])[-9:-4]}", c["path"]) for c in _rg_list(tpl)]
            return nui.update(choices=ch, value=[])
        def _bump_(n): return (n or 0) + 1

        # eventos
        tpl_dd.change(lambda t: _rg_estilo(t), [tpl_dd], [modo])
        modo.change(lambda m: (nui.update(visible=m == "Got Talent"), nui.update(visible=m == "La Voz")), [modo], [g_gt, g_lv])
        tail = lambda ev: ev.then(_bump_, [tick], [tick]).then(_choices, [tpl_dd], [sel])

        def _gt(tpl, n, *a, juezes):
            def _f():
                b = _rg_prep(tpl); return _rg_run(b, _rg_gt_jobs(b, a[:4], a[4:8], n, juezes))
            return _rg_exec(_f)
        gt_in = [tpl_dd, n_gt] + gt_img + gt_pr
        for j, b in enumerate(gt_b, 1):
            tail(b.click(lambda *a, _j=j: _gt(*a, juezes=[_j]), gt_in, [status]))
        tail(gt_all.click(lambda *a: _gt(*a, juezes=[1, 2, 3, 4]), gt_in, [status]))

        def _lv(tpl, na, ng, nd, *a, juezes):
            def _f():
                b = _rg_prep(tpl)
                return _rg_run(b, _rg_lv_jobs(b, a[0:4], a[4:8], a[8:12], a[12:16], a[16:20], na, ng, nd, juezes))
            return _rg_exec(_f)
        lv_in = [tpl_dd, n_a, n_g, n_d] + lv_ia + lv_id + lv_pa + lv_pg + lv_pd
        for j, b in enumerate(lv_b, 1):
            tail(b.click(lambda *a, _j=j: _lv(*a, juezes=[_j]), lv_in, [status]))
        tail(lv_all.click(lambda *a: _lv(*a, juezes=[1, 2, 3, 4]), lv_in, [status]))

        btn_ref.click(_bump_, [tick], [tick]).then(_choices, [tpl_dd], [sel])
        b_sel.click(lambda t, s: _rg_regen(t, s or []), [tpl_dd, sel], [status])
        b_selall.click(lambda t: nui.update(value=[c["path"] for c in _rg_list(t)]), [tpl_dd], [sel])
