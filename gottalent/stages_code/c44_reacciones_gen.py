# CELDA 44 (proyecto) — Reacciones de jueces GENERADAS dentro de la automatización (Etapa 3).
# Código NUEVO y aislado: no toca el timeline ni el lipsync. Los clips se guardan en las MISMAS carpetas de
# plantilla que los subidos a mano (reacciones_primera/segunda_mitad y reacciones_lavoz/juez_N/<estado>),
# con prefijo "gen_", así que el armado del timeline funciona exactamente igual.
# Datos de cada clip (imagen origen, prompt) en <plantilla>/video/reacciones_gen/manifest.json → permite regenerar.
import random as _rg_random
import tempfile as _rg_tf

try:
    from gottalent.ui_kit import *
except ImportError:
    from ui_kit import *   # notebook: ui_kit.py en la misma carpeta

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


def build_reacciones_gen_ui(tpl_dd, tpl_val_fn):
    """Panel de reacciones de jueces generadas con LTX (alternativa a subirlas).
    Devuelve el widget listo para insertarlo en la pestaña Etapa 3."""
    d_res = dd("📐 Resolución reacciones",
               list(LTX_RES_CHOICES) + [r for r in ("768p", "1080p") if r not in LTX_RES_CHOICES],
               value=LTX_UI_CFG["far_res"])
    d_asp = dd("📏 Aspect ratio (reacciones)", LTX_ASPECT_CHOICES, value=LTX_UI_CFG["far_aspect"])
    d_dur = dd("⏱️ Duración de cada reacción", ["2s", "3s", "5s"],
               value=f"{int(LTX_UI_CFG['far_dur'])}s")
    _RG_CFG.update(res=d_res.value, aspect=d_asp.value, dur=d_dur.value)
    d_res.observe(lambda _c: _RG_CFG.update(res=d_res.value), names="value")
    d_asp.observe(lambda _c: _RG_CFG.update(aspect=d_asp.value), names="value")
    d_dur.observe(lambda _c: _RG_CFG.update(dur=d_dur.value), names="value")

    modo = radio("Tipo de plantilla (se ajusta solo al elegirla)", ["Got Talent", "La Voz"],
                 value="Got Talent")

    # ── Got Talent ──
    n_gt = slider("Reacciones por juez (mitad en 1ª mitad, mitad en 2ª)", 2, 12, 6, step=2)
    gt_img, gt_pr = [], []
    gt_cols = []
    for j in range(1, 5):
        im = upload(f"Juez {j}", accept=".png,.jpg,.jpeg")
        pr = text(value=RG_PROMPT_GT, rows=3)
        gt_img.append(im); gt_pr.append(pr)
        gt_cols.append(col(im, pr))

    def _gt_run(juezes):
        def _f():
            tpl = tpl_val_fn()
            b = _rg_prep(tpl)
            return _rg_run(b, _rg_gt_jobs(b, [upload_first(x) for x in gt_img],
                                          [x.value for x in gt_pr], n_gt.value, juezes))
        return _rg_exec(_f)
    gt_b = [btn(f"▶️ J{j}", small=True) for j in range(1, 5)]
    gt_all = btn("🚀 Generar todos (Got Talent)", small=True, primary=True)
    for j, b in enumerate(gt_b, 1):
        bind(b, lambda _j=j: _gt_run([_j]))
    bind(gt_all, lambda: _gt_run([1, 2, 3, 4]))
    g_gt = col(row(*gt_cols), row(*gt_b, gt_all))

    # ── La Voz ──
    n_a = slider("Antes de girarse / juez", 1, 8, 3)
    n_g = slider("Girándose / juez", 1, 8, 4)
    n_d = slider("Ya girado / juez", 1, 8, 3)
    lv_ia, lv_id, lv_pa, lv_pg, lv_pd = [], [], [], [], []
    lv_cols = []
    for j in range(1, 5):
        ia = upload("Antes", accept=".png,.jpg,.jpeg")
        idd = upload("Girado", accept=".png,.jpg,.jpeg")
        pa = text("Prompt antes", value=RG_PROMPT_LV_ANTES, rows=2)
        pg = text("Prompt girando", value=RG_PROMPT_LV_GIRANDO, rows=2)
        pd = text("Prompt girado", value=RG_PROMPT_LV_GIRADO, rows=2)
        lv_ia.append(ia); lv_id.append(idd)
        lv_pa.append(pa); lv_pg.append(pg); lv_pd.append(pd)
        lv_cols.append(col(L(f"**Juez {j}**"), row(ia, idd), pa, pg, pd))

    def _lv_run(juezes):
        def _f():
            tpl = tpl_val_fn()
            b = _rg_prep(tpl)
            return _rg_run(b, _rg_lv_jobs(b, [upload_first(x) for x in lv_ia],
                                           [upload_first(x) for x in lv_id],
                                           [x.value for x in lv_pa], [x.value for x in lv_pg],
                                           [x.value for x in lv_pd],
                                           n_a.value, n_g.value, n_d.value, juezes))
        return _rg_exec(_f)
    lv_b = [btn(f"▶️ J{j}", small=True) for j in range(1, 5)]
    lv_all = btn("🚀 Generar todos (La Voz)", small=True, primary=True)
    for j, b in enumerate(lv_b, 1):
        bind(b, lambda _j=j: _lv_run([_j]))
    bind(lv_all, lambda: _lv_run([1, 2, 3, 4]))
    g_lv = col(row(n_a, n_g, n_d), row(*lv_cols), row(*lv_b, lv_all))

    status = out("Estado reacciones generadas", lines=2)

    def _switch_modo(_c=None):
        es_gt = (modo.value == "Got Talent")
        g_gt.layout.display = "" if es_gt else "none"
        g_lv.layout.display = "none" if es_gt else ""
    modo.observe(_switch_modo, names="value")
    _switch_modo()

    # ── Lista: ver / regenerar uno o varios ──
    sel = selmulti("Seleccionados", [])
    btn_ref = btn("🔄 Actualizar lista", small=True)
    b_sel = btn("🔁 Regenerar seleccionados", small=True)
    b_selall = btn("☑️ Marcar todos", small=True)

    def _sel_choices():
        tpl = tpl_val_fn()
        return [(f"J{c['juez']} {_RG_LBL.get(c['tipo'], '')} {os.path.basename(c['path'])[-9:-4]}", c["path"])
                for c in _rg_list(tpl)]
    def _refresh_sel():
        update_dd(sel, _sel_choices(), [])
    _refresh_sel()

    def _on_sel():
        tpl = tpl_val_fn()
        return _rg_regen(tpl, list(sel.value) or [])
    bind(b_sel, _on_sel, outputs=[status], after=[_refresh_sel, lambda: refresher.refresh()])

    def _marcar_todos(_e):
        ch = _sel_choices()
        update_dd(sel, ch, [p for _l, p in ch])
    b_selall.on_click(_marcar_todos)
    btn_ref.on_click(lambda _e: (_refresh_sel(), refresher.refresh()))

    def _builder():
        tpl = tpl_val_fn()
        rows = _rg_list(tpl)
        if not rows:
            return [md("_Aún no hay reacciones generadas._")]
        kids = []
        for k in range(0, len(rows), 4):
            cells = []
            for c in rows[k:k + 4]:
                b = btn("🔄", small=True)
                b.on_click(lambda _e, _t=tpl, _p=c["path"]: set_value(status, _rg_regen(_t, [_p])))
                cells.append(col(video_w(c["path"]),
                                  md(f"J{c['juez']} · {_RG_LBL.get(c['tipo'], c['tipo'])} · "
                                     f"{os.path.basename(c['path'])[-9:-4]}"), b))
            kids.append(row(*cells))
        return kids
    refresher = Refresher(_builder)

    # la plantilla activa cambia el tipo de panel (Got Talent / La Voz)
    if tpl_dd is not None:
        tpl_dd.observe(lambda _c: set_value(modo, _rg_estilo(tpl_val_fn())), names="value")

    return accordion(
        "😮 Reacciones de jueces — generar con LTX (alternativa a subirlas)",
        md("Genera clips 5 s por juez; se guardan en la plantilla igual que los subidos y el timeline los usa sin cambios. "
           "Cada tanda **reemplaza** los clips «gen_» anteriores de ese juez/tipo (los que subiste no se tocan)."),
        row(d_res, d_asp, d_dur),
        modo,
        g_gt, g_lv,
        status,
        md("**Clips generados** — marca varios y regenera, o usa 🔄 en cada uno."),
        row(btn_ref, b_sel, b_selall),
        sel,
        refresher,
        open=False)
