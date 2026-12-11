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

_RG_ADD = "➕ Añadir (conservar las existentes)"
_RG_REP = "♻️ Reemplazar tanda"
_RG_SEL = set()   # rutas marcadas en la lista de clips generados (se lee al pintar el panel)

def _rg_next_idx(od, j, tipo, man):
    """Siguiente número libre gen_j{j}_{tipo}_NN.mp4 (para AÑADIR sin pisar ninguno)."""
    pat = re.compile(rf"^gen_j{j}_{tipo}_(\d+)\.mp4$")
    mx = 0
    names = list(os.listdir(od)) if os.path.isdir(od) else []
    names += [os.path.basename(c["path"]) for c in man["clips"]]
    for f in names:
        m = pat.match(f)
        if m: mx = max(mx, int(m.group(1)))
    return mx + 1

def _rg_rm_clip(base, man, c):
    """Borra un clip generado (mp4 + copia de su imagen origen + entrada del manifest). Solo toca archivos gen_."""
    try: os.remove(c["path"])
    except Exception: pass
    try:
        sdir = os.path.join(_rg_dir(base), "src")
        stem = os.path.splitext(os.path.basename(c["path"]))[0]
        s0 = c.get("src") or ""
        if os.path.dirname(s0) == sdir and os.path.splitext(os.path.basename(s0))[0] == stem:
            os.remove(s0)
    except Exception: pass
    if c in man["clips"]: man["clips"].remove(c)

def _rg_run(base, jobs, add=False):
    """jobs: lista de (tipo, juez, n, img, prompt).
    add=False → reemplaza los gen_ anteriores de ese tipo/juez (comportamiento original).
    add=True  → AÑADE clips nuevos con número libre, sin tocar los existentes.
    lv_girando (1 por juez) siempre se reemplaza: solo se regenera o se elimina."""
    man = _rg_man_load(base); ok = fail = 0; errs = []
    for tipo, j, n, img, prompt in jobs:
        n = 1 if tipo == "lv_girando" else int(n)
        if n <= 0: continue
        if not img: errs.append(f"J{j} {tipo}: falta imagen"); continue
        if not (prompt or "").strip(): errs.append(f"J{j} {tipo}: prompt vacío"); continue
        od = _rg_out_dir(base, tipo, j)
        replace = (not add) or tipo == "lv_girando"
        start = 1 if replace else _rg_next_idx(od, j, tipo, man)
        keep = []; bad = 0
        for k in range(start, start + n):
            out = os.path.join(od, f"gen_j{j}_{tipo}_{k:02d}.mp4")
            try:
                _rg_gen_one(img, prompt, out); ok += 1; keep.append(out)
                # copia propia de la imagen origen: regenerar este clip más tarde usa SU imagen aunque cambies la del juez
                snap = os.path.join(_rg_dir(base), "src", os.path.splitext(os.path.basename(out))[0] + (os.path.splitext(img)[1] or ".png"))
                try: shutil.copyfile(img, snap)
                except Exception: snap = img
                man["clips"] = [c for c in man["clips"] if c["path"] != out] + [
                    {"path": out, "juez": j, "tipo": tipo, "src": snap, "prompt": prompt}]
                _rg_man_save(base, man)
                log(f"[REAC GEN] ✅ {os.path.basename(out)}")
            except Exception as e:
                fail += 1; bad += 1; errs.append(f"J{j} {tipo} #{k}: {e}"); log(f"[REAC GEN] ❌ {out}: {e}")
        if replace and not bad:   # limpia sobrantes de una tanda anterior más larga
            for c in list(man["clips"]):
                if c["juez"] == j and c["tipo"] == tipo and c["path"] not in keep:
                    _rg_rm_clip(base, man, c)
    _rg_man_save(base, man)
    return f"{'✅' if not errs else '⚠️'} {ok} clips generados, {len(errs)} problema(s)." + \
           ("\n" + "\n".join(errs[:6]) if errs else "")

def _rg_prep(tpl):
    if not tpl: raise RuntimeError("Selecciona una plantilla.")
    if not _LTX_PATHS: raise RuntimeError("Descarga/inicializa LTX primero (pestaña Modelos LTX).")
    return _rg_base(tpl)

def _rg_gt_jobs(base, imgs, prompts, n, juezes, half="Repartir en ambas"):
    jobs = []
    n = int(n)
    if str(half).startswith("Solo 1"): n1, n2 = n, 0
    elif str(half).startswith("Solo 2"): n1, n2 = 0, n
    else: n1 = (n + 1) // 2; n2 = n - n1
    for j in juezes:
        src = _rg_src(base, f"gt_juez_{j}", imgs[j - 1], os.path.join(base, PLANTILLA_SUBDIRS["jueces_imagenes"], f"juez_{j}.png"))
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

def _rg_delete(tpl, paths):
    """Elimina clips GENERADOS (los subidos a mano no aparecen en la lista y no se tocan)."""
    def _f():
        base = _rg_base(tpl); man = _rg_man_load(base); by = {c["path"]: c for c in man["clips"]}
        n_ok = 0; errs = []
        for p in paths:
            c = by.get(p)
            if not c: errs.append(f"{os.path.basename(p)}: no es un clip generado"); continue
            _rg_rm_clip(base, man, c); _RG_SEL.discard(p); n_ok += 1
        _rg_man_save(base, man)
        return f"{'🗑️' if not errs else '⚠️'} {n_ok} eliminado(s)." + ("\n" + "\n".join(errs[:6]) if errs else "")
    return _rg_exec(_f)

def _rg_num(path):
    m = re.search(r"_(\d+)\.mp4$", os.path.basename(path)); return m.group(1) if m else "?"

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
    """Se llama dentro del gr.Blocks (pestaña Etapa 3). Crea componentes pequeños y cablea sus eventos."""
    with gr.Accordion("😮 Reacciones de jueces — generar con LTX (alternativa a subirlas)", open=False):
        gr.Markdown("Genera clips por juez; se guardan en la plantilla igual que los subidos y el timeline los usa sin cambios. "
                    "En modo **➕ Añadir** cada tanda suma clips nuevos sin tocar los existentes (puedes cambiar el prompt entre tandas); "
                    "en **♻️ Reemplazar** sustituye los «gen_» anteriores de ese juez/tipo. Los que subiste a mano no se tocan. "
                    "«Girándose» (La Voz) es 1 por juez: solo se regenera o se elimina.")
        with gr.Row():
            d_res = gr.Dropdown(label="📐 Resolución reacciones", choices=list(LTX_RES_CHOICES) + [r for r in ("768p", "1080p") if r not in LTX_RES_CHOICES], value=LTX_UI_CFG["far_res"])
            d_asp = gr.Dropdown(label="📏 Aspect ratio (reacciones)", choices=LTX_ASPECT_CHOICES, value=LTX_UI_CFG["far_aspect"],
                                info="Auto sigue la imagen de referencia. Solo aplica si eliges 1080p/768p/720p/540p/480p.")
            d_dur = gr.Dropdown(label="⏱️ Duración de cada reacción", choices=["2s", "3s", "5s"], value=f"{int(LTX_UI_CFG['far_dur'])}s")
        _RG_CFG.update(res=d_res.value, aspect=d_asp.value, dur=d_dur.value)
        d_res.change(lambda v: _RG_CFG.update(res=v), [d_res], [])
        d_asp.change(lambda v: _RG_CFG.update(aspect=v), [d_asp], [])
        d_dur.change(lambda v: _RG_CFG.update(dur=v), [d_dur], [])
        modo = gr.Radio(["Got Talent", "La Voz"], value="Got Talent", label="Tipo de plantilla (se ajusta solo al elegirla)")
        add_mode = gr.Radio([_RG_ADD, _RG_REP], value=_RG_ADD, label="Al generar")
        tick = gr.State(0)
        # ── Got Talent ──
        with gr.Group(visible=True) as g_gt:
            with gr.Row():
                n_gt = gr.Slider(1, 12, value=6, step=1, label="Reacciones por juez")
                gt_half = gr.Radio(["Repartir en ambas", "Solo 1ª mitad", "Solo 2ª mitad"], value="Repartir en ambas", label="Dónde van")
            gt_img, gt_pr = [], []
            with gr.Row():
                for j in range(1, 5):
                    with gr.Column(min_width=120):
                        gt_img.append(gr.Image(label=f"Juez {j}", type="filepath", height=110, sources=["upload"]))
                        gt_pr.append(gr.Textbox(value=RG_PROMPT_GT, lines=3, max_lines=3, show_label=False, container=False))
            with gr.Row():
                gt_b = [gr.Button(f"▶️ J{j}", size="sm") for j in range(1, 5)]
                gt_all = gr.Button("🚀 Generar todos (Got Talent)", variant="primary", size="sm")
        # ── La Voz ──
        with gr.Group(visible=False) as g_lv:
            with gr.Row():
                n_a = gr.Slider(0, 8, value=3, step=1, label="Antes de girarse / juez")
                n_g = gr.State(1)   # Girándose: siempre 1 por juez (solo regenerar / eliminar)
                n_d = gr.Slider(0, 8, value=3, step=1, label="Ya girado / juez")
            lv_ia, lv_id, lv_pa, lv_pg, lv_pd = [], [], [], [], []
            with gr.Row():
                for j in range(1, 5):
                    with gr.Column(min_width=140):
                        gr.Markdown(f"**Juez {j}**")
                        with gr.Row():
                            lv_ia.append(gr.Image(label="Antes", type="filepath", height=90, sources=["upload"]))
                            lv_id.append(gr.Image(label="Girado", type="filepath", height=90, sources=["upload"]))
                        lv_pa.append(gr.Textbox(value=RG_PROMPT_LV_ANTES, lines=2, max_lines=2, label="Prompt antes", container=True))
                        lv_pg.append(gr.Textbox(value=RG_PROMPT_LV_GIRANDO, lines=2, max_lines=2, label="Prompt girando (1 por juez)"))
                        lv_pd.append(gr.Textbox(value=RG_PROMPT_LV_GIRADO, lines=2, max_lines=2, label="Prompt girado"))
            with gr.Row():
                lv_b = [gr.Button(f"▶️ J{j}", size="sm") for j in range(1, 5)]
                lv_all = gr.Button("🚀 Generar todos (La Voz)", variant="primary", size="sm")
        status = gr.Textbox(label="Estado reacciones generadas", interactive=False, lines=2)

        # ── Lista: marcar / regenerar / eliminar ──
        gr.Markdown("**Clips generados** — marca la casilla sobre cada clip para acciones en lote, o usa 🔄 / 🗑️ en cada uno.")
        with gr.Row():
            btn_ref = gr.Button("🔄 Actualizar lista", size="sm")
            b_selall = gr.Button("☑️ Marcar todos", size="sm")
            b_selnone = gr.Button("☐ Desmarcar", size="sm")
            b_sel = gr.Button("🔁 Regenerar marcados", size="sm", variant="secondary")
            b_del = gr.Button("🗑️ Eliminar marcados", size="sm", variant="stop")

        def _bump_(n): return (n or 0) + 1

        @gr.render(inputs=[tick, tpl_dd])
        def _panel(_t, tpl):
            rows = _rg_list(tpl)
            if not rows: gr.Markdown("_Aún no hay reacciones generadas._"); return
            for k in range(0, len(rows), 4):
                with gr.Row():
                    for c in rows[k:k + 4]:
                        with gr.Column(min_width=150):
                            cb = gr.Checkbox(label=f"J{c['juez']} · {_RG_LBL.get(c['tipo'], c['tipo'])} · {_rg_num(c['path'])}",
                                             value=c["path"] in _RG_SEL, container=False)
                            cb.input(lambda v, _p=c["path"]: (_RG_SEL.add(_p) if v else _RG_SEL.discard(_p)), [cb], [])
                            gr.Video(value=c["path"], height=100, interactive=False, show_label=False)
                            with gr.Row():
                                b = gr.Button("🔄", size="sm", min_width=40)
                                d = gr.Button("🗑️", size="sm", min_width=40, variant="stop")
                            b.click(lambda t, _p=c["path"]: _rg_regen(t, [_p]), [tpl_dd], [status]).then(_bump_, [tick], [tick])
                            d.click(lambda t, _p=c["path"]: _rg_delete(t, [_p]), [tpl_dd], [status]).then(_bump_, [tick], [tick])

        # eventos
        tpl_dd.change(lambda t: _rg_estilo(t), [tpl_dd], [modo])
        modo.change(lambda m: (gr.update(visible=m == "Got Talent"), gr.update(visible=m == "La Voz")), [modo], [g_gt, g_lv])
        tail = lambda ev: ev.then(_bump_, [tick], [tick])

        def _gt(tpl, n, half, addm, *a, juezes):
            def _f():
                b = _rg_prep(tpl); return _rg_run(b, _rg_gt_jobs(b, a[:4], a[4:8], n, juezes, half), add=(addm == _RG_ADD))
            return _rg_exec(_f)
        gt_in = [tpl_dd, n_gt, gt_half, add_mode] + gt_img + gt_pr
        for j, b in enumerate(gt_b, 1):
            tail(b.click(lambda *a, _j=j: _gt(*a, juezes=[_j]), gt_in, [status]))
        tail(gt_all.click(lambda *a: _gt(*a, juezes=[1, 2, 3, 4]), gt_in, [status]))

        def _lv(tpl, na, ng, nd, addm, *a, juezes):
            def _f():
                b = _rg_prep(tpl)
                return _rg_run(b, _rg_lv_jobs(b, a[0:4], a[4:8], a[8:12], a[12:16], a[16:20], na, 1, nd, juezes), add=(addm == _RG_ADD))
            return _rg_exec(_f)
        lv_in = [tpl_dd, n_a, n_g, n_d, add_mode] + lv_ia + lv_id + lv_pa + lv_pg + lv_pd
        for j, b in enumerate(lv_b, 1):
            tail(b.click(lambda *a, _j=j: _lv(*a, juezes=[_j]), lv_in, [status]))
        tail(lv_all.click(lambda *a: _lv(*a, juezes=[1, 2, 3, 4]), lv_in, [status]))

        def _sel_regen(t):
            ps = list(_RG_SEL)
            if not ps: return "Marca al menos un clip."
            r = _rg_regen(t, ps)
            if r != _BUSY_MSG: _RG_SEL.clear()
            return r
        def _sel_del(t):
            ps = list(_RG_SEL)
            if not ps: return "Marca al menos un clip."
            return _rg_delete(t, ps)
        def _sel_all(t): _RG_SEL.clear(); _RG_SEL.update(c["path"] for c in _rg_list(t))
        def _sel_none(): _RG_SEL.clear()

        btn_ref.click(_bump_, [tick], [tick])
        b_sel.click(_sel_regen, [tpl_dd], [status]).then(_bump_, [tick], [tick])
        b_del.click(_sel_del, [tpl_dd], [status]).then(_bump_, [tick], [tick])
        b_selall.click(_sel_all, [tpl_dd], []).then(_bump_, [tick], [tick])
        b_selnone.click(_sel_none, [], []).then(_bump_, [tick], [tick])
