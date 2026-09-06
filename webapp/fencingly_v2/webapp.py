"""Web de analisis (Gradio) que se levanta desde Colab: arbitrar un clip, explorar tipos de tocado, buscar tiradores,
ver el modelo y los datos. Todo carga perezosamente desde AppData (rutas); los modulos opcionales (taxonomy,
fencer_stats, clip_stats, fie_client) se usan si existen.

Uso en Colab:   app = webapp.build_app(webapp.AppData(work_dir=WORK_DIR, npz_dir=NPZ_DIR, manifest_csv=..., bundle_zip=...))
                app.launch(share=True)      # da un enlace publico temporal
"""
import json, os, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
try:                      # gr debe ser GLOBAL del modulo: Gradio resuelve la anotacion `evt: gr.SelectData` por nombre
    import gradio as gr
except Exception:         # (sin gradio el resto del paquete sigue funcionando)
    gr = None


@dataclass
class AppData:
    work_dir: str
    npz_dir: str | None = None
    manifest_csv: str | None = None
    index_csv: str | None = None
    bundle_zip: str | None = None
    taxonomy_csv: str | None = None
    clip_stats_csv: str | None = None
    clips_dirs: list = field(default_factory=list)
    pose_weights: str = "yolo11s-pose.pt"
    pose_imgsz: int = 640
    _cache: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ carga perezosa
    def manifest(self) -> pd.DataFrame:
        if "man" not in self._cache:
            p = self.manifest_csv or os.path.join(self.work_dir, "manifest_foil.csv")
            self._cache["man"] = pd.read_csv(p, low_memory=False) if os.path.isfile(p) else pd.DataFrame()
        return self._cache["man"]

    def index(self) -> pd.DataFrame:
        if "index" not in self._cache:
            p = self.index_csv or (os.path.join(self.npz_dir, "index.csv") if self.npz_dir else None)
            self._cache["index"] = pd.read_csv(p, low_memory=False) if p and os.path.isfile(p) else pd.DataFrame()
        return self._cache["index"]

    def taxonomy(self) -> pd.DataFrame:
        if "tax" not in self._cache:
            p = self.taxonomy_csv or os.path.join(self.work_dir, "taxonomy.csv")
            self._cache["tax"] = pd.read_csv(p, low_memory=False) if os.path.isfile(p) else pd.DataFrame()
        return self._cache["tax"]

    def clip_stats(self) -> pd.DataFrame:
        if "cs" not in self._cache:
            p = self.clip_stats_csv or os.path.join(self.work_dir, "clip_stats.csv")
            self._cache["cs"] = pd.read_csv(p, low_memory=False) if os.path.isfile(p) else pd.DataFrame()
        return self._cache["cs"]

    def model(self):
        if "model" not in self._cache:
            self._cache["model"] = (None, {})
            if self.bundle_zip and os.path.isfile(self.bundle_zip):
                from . import train as TR
                self._cache["model"] = TR.load_bundle(self.bundle_zip)
        return self._cache["model"]

    def set_bundle(self, path: str):
        self.bundle_zip = path; self._cache.pop("model", None)
        return self.model()

    def extractor(self):
        if "ext" not in self._cache:
            from . import pose as P
            self._cache["ext"] = P.PoseExtractor(self.pose_weights, imgsz=self.pose_imgsz)
        return self._cache["ext"]

    def fencer_index(self):
        if "fx" not in self._cache:
            from .data_source import FencerIndex
            self._cache["fx"] = FencerIndex(self.manifest()) if len(self.manifest()) else None
        return self._cache["fx"]

    def video_path(self, clip_id: str) -> str | None:
        """Ruta local del video si existe; si no, la URL del manifiesto (el navegador la reproduce si el servidor lo permite)."""
        for d in list(self.clips_dirs) + ([os.path.dirname(self.npz_dir)] if self.npz_dir else []) + [self.work_dir]:
            for sub in ("", "clips", "clips_tmp"):
                p = os.path.join(d, sub, f"{clip_id}.mp4")
                if os.path.isfile(p):
                    return p
        man = self.manifest()
        if len(man) and "download_url" in man.columns:
            m = man[man.clip_id == clip_id]
            if len(m) and isinstance(m.download_url.iloc[0], str):
                return m.download_url.iloc[0]
        return None


def _opt(name):
    try:
        import importlib
        return importlib.import_module(f"fencingly_v2.{name}")
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------- pestanas
def _tab_judge(data: AppData):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import infer as INF

    def run(video):
        if video is None:
            return "Sube un clip (.mp4) con el overlay FIE visible.", None, None, ""
        t0 = time.time()
        model, _ = data.model()
        res = INF.judge(video, model, data.extractor(), wav_dir=os.path.join(data.work_dir, "wav"))
        if res.get("decision") is None and res.get("error"):
            return f"No se pudo arbitrar: {res['error']}", None, None, ""
        head = (f"## Tocado para la **{res['decision'].upper()}**\n\n{res['como']}  \n"
                f"Luces validas: **{res['luces']}** | primera luz: {res['primera_luz']} | dt: {res['dt_ms']} ms | tocado en {res['t_touch_s']} s | "
                f"cobertura de poses: {res['cobertura']} | avisos: {res['avisos'] or 'ninguno'}  \n"
                f"Segunda opinion por reglas FIE: **{res['reglas']}** ({res.get('reglas_confianza')}) | {time.time() - t0:.1f} s")
        fig = None
        if res.get("attention") is not None:
            fig, ax = plt.subplots(figsize=(8, 2.2)); a = res["attention"]; t = (np.arange(len(a)) - (len(a) - 1 - 9)) / 30.0
            ax.plot(t, a); ax.axvline(0, color="cyan"); ax.set_xlabel("s respecto al tocado"); ax.set_title("atencion temporal del modelo"); fig.tight_layout()
        img = INF.render_touch_frame(res)
        return head, img, fig, res["explicacion_reglas"]

    with gr.Tab("Arbitrar un clip"):
        gr.Markdown("Sube un clip de florete con el overlay FIE. Pipeline: luces → ventana → poses → rasgos → modelo (+ reglas FIE como segunda opinion).")
        with gr.Row():
            vid = gr.Video(label="clip .mp4")
            with gr.Column():
                out_md = gr.Markdown(); img = gr.Image(label="esqueletos justo antes del tocado (verde izq, rojo der)")
        with gr.Row():
            fig = gr.Plot(label="atencion temporal"); expl = gr.Textbox(label="explicacion por reglas FIE", lines=8)
        gr.Button("Arbitrar", variant="primary").click(run, inputs=[vid], outputs=[out_md, img, fig, expl])


def _tab_taxonomy(data: AppData):
    tax = data.taxonomy()
    with gr.Tab("Tipos de tocado"):
        if not len(tax):
            gr.Markdown("No hay `taxonomy.csv` todavia: ejecuta la seccion de taxonomia del notebook 3."); return
        cols = [c for c in ("clip_id", "cluster_name", "rule_label", "action_type", "footwork", "distance", "tempo", "lights", "scorer_side", "fotl_name", "fotr_name", "tournament_id") if c in tax.columns]
        names = ["(todos)"] + sorted(tax["cluster_name"].dropna().astype(str).unique().tolist()) if "cluster_name" in tax.columns else ["(todos)"]
        gr.Markdown("Cada punto es un tocado; el color es su tipo (nombre legible). Filtra por tipo, selecciona una fila y se reproduce el video.")
        with gr.Row():
            sel = gr.Dropdown(names, value="(todos)", label="tipo de tocado")
            info = gr.Markdown(f"{len(tax)} tocados, {tax['cluster_name'].nunique() if 'cluster_name' in tax.columns else 0} tipos")
        try:
            plot = gr.ScatterPlot(tax, x="x2d", y="y2d", color="cluster_name" if "cluster_name" in tax.columns else None,
                                  tooltip=[c for c in ("clip_id", "rule_label") if c in tax.columns], height=420, label="mapa de tocados (PCA 2D)")
        except Exception:
            plot = None
        table = gr.Dataframe(tax[cols], label="tocados (selecciona una fila)", interactive=False, wrap=True)
        with gr.Row():
            video = gr.Video(label="video del tocado"); desc = gr.Markdown()

        def filt(name):
            d = tax if name == "(todos)" else tax[tax["cluster_name"].astype(str) == name]
            return d[cols], f"{len(d)} tocados" + (f" del tipo **{name}**" if name != "(todos)" else "")
        sel.change(filt, inputs=[sel], outputs=[table, info])

        def pick(evt: gr.SelectData, df):
            try:
                row = df.iloc[evt.index[0]] if isinstance(evt.index, (list, tuple)) else df.iloc[int(evt.index)]
            except Exception:
                return None, "selecciona una fila"
            cid = str(row["clip_id"]); p = data.video_path(cid)
            txt = " | ".join(f"**{c}**: {row[c]}" for c in cols if c != "clip_id" and pd.notna(row.get(c)))
            return p, f"`{cid}`  \n{txt}" + ("" if p else "  \n(video no disponible en local)")
        table.select(pick, inputs=[table], outputs=[video, desc])


def _tab_fencers(data: AppData):
    import matplotlib; matplotlib.use("Agg")
    FS = _opt("fencer_stats"); CS = _opt("clip_stats")
    man = data.manifest(); fx = data.fencer_index()
    with gr.Tab("Tiradores"):
        if fx is None:
            gr.Markdown("No hay manifiesto cargado."); return
        gr.Markdown("Busca un tirador: estadisticas de asaltos (metadatos de 34k tocados), y si hay clips procesados, mano, altura relativa, posicion en pista y tipos de accion.")
        with gr.Row():
            q = gr.Textbox(label="nombre (parcial)", placeholder="kiefer"); cand = gr.Dropdown([], label="coincidencias (nombre · tocados)")
        prof_md = gr.Markdown(); fig = gr.Plot(label="perfil")
        with gr.Row():
            t_year = gr.Dataframe(label="por ano", interactive=False); t_riv = gr.Dataframe(label="rivales (cara a cara)", interactive=False)
        with gr.Row():
            t_type = gr.Dataframe(label="por tipo de competicion", interactive=False); t_country = gr.Dataframe(label="por pais / sede (torneos favoritos)", interactive=False)
        t_video = gr.Dataframe(label="estadisticas de video (altura relativa, pista, tempo, acciones; la mano NO es fiable desde la pose)", interactive=False)
        with gr.Row():
            btn_pdf = gr.Button("Exportar dossier PDF de scouting", variant="primary"); pdf_file = gr.File(label="dossier PDF")
        clips_tbl = gr.Dataframe(label="tocados del tirador (selecciona uno para ver el video)", interactive=False)
        with gr.Row():
            video = gr.Video(label="video"); vdesc = gr.Markdown()
        state = gr.State({})
        TN = _opt("tournaments"); DO = _opt("dossier"); FIE = _opt("fie_client")

        def fie_lookup(name):
            if FIE is None:
                return None
            try:
                cli = FIE.FIEClient(cache_dir=os.path.join(data.work_dir, "fie_cache"))
                ath = cli.find_athlete(name)
                if not ath:
                    return None
                prof = cli.athlete_profile(ath["id"])
                return {k: prof.get(k) for k in ("id", "name", "countryCode", "hand", "date", "age", "height", "licenseNumber") if prof.get(k) is not None}
            except Exception:
                return None

        def export_pdf(st):
            name = (st or {}).get("name")
            if not name or DO is None:
                return None
            out = os.path.join(data.work_dir, f"dossier_{name.replace(' ', '_')}.pdf")
            cs = data.clip_stats(); tx = data.taxonomy()
            DO.build_dossier(name, man, out, clip_stats_df=cs if len(cs) else None, taxonomy_df=tx if len(tx) else None, fie_info=fie_lookup(name))
            return out
        btn_pdf.click(export_pdf, inputs=[state], outputs=[pdf_file])

        def search(text):
            hits = fx.search(text, limit=20)
            return gr.Dropdown(choices=[f"{n} · {c}" for n, c in hits], value=(f"{hits[0][0]} · {hits[0][1]}" if hits else None))
        q.submit(search, inputs=[q], outputs=[cand]); q.change(search, inputs=[q], outputs=[cand])

        def show(choice):
            if not choice:
                return "", None, None, None, None, None, None, None, {}
            name = choice.rsplit(" · ", 1)[0]
            clips = fx.clips_of(name)
            md = f"## {name}\n\n{len(clips)} tocados en {clips['tournament_id'].nunique()} torneos ({int(clips['year'].min()) if clips['year'].notna().any() else '?'}-{int(clips['year'].max()) if clips['year'].notna().any() else '?'}) | tocados ganados: **{clips['won'].mean():.1%}**"
            fi = fie_lookup(name)
            if fi:
                md += f"\n\n**FIE**: {fi.get('countryCode', '')} · mano {fi.get('hand', '?')} · nacimiento {fi.get('date', '?')} ({fi.get('age', '?')} anos)" + (f" · altura {fi.get('height')} cm" if fi.get("height") else "")
            ttype = tcountry = None
            if TN is not None:
                try:
                    man_t = TN.annotate(man, TN.TOURNAMENTS_CSV) if "comp_type" not in man.columns else man
                    ttype = TN.fencer_by_tournament_type(man_t, name).reset_index(); tcountry = TN.fencer_by_country(man_t, name).reset_index().head(12)
                except Exception:
                    pass
            figp, ty, tr = None, None, None
            if FS is not None:
                try:
                    prof = FS.fencer_profile(man, name)
                    md += "\n\n" + FS.profile_markdown(prof) if hasattr(FS, "profile_markdown") else ""
                    figp = FS.plot_profile(prof) if hasattr(FS, "plot_profile") else None
                    ty = pd.DataFrame(prof.get("by_year")) if isinstance(prof.get("by_year"), (list, dict)) else prof.get("by_year")
                    tr = pd.DataFrame(prof.get("rivals")) if isinstance(prof.get("rivals"), (list, dict)) else prof.get("rivals")
                except Exception as e:
                    md += f"\n\n(fencer_stats: {e!r})"
            if ty is None:
                ty = clips.groupby("year").agg(tocados=("won", "size"), ganados=("won", "mean")).reset_index()
            if tr is None:
                tr = clips.groupby("opponent").agg(tocados=("won", "size"), ganados=("won", "mean")).sort_values("tocados", ascending=False).head(15).reset_index()
            tv = None
            cs = data.clip_stats()
            ncol = "fencer_name" if "fencer_name" in cs.columns else "name"
            if len(cs) and ncol in cs.columns:
                mine = cs[cs[ncol] == name]
                if len(mine):
                    if CS is not None and hasattr(CS, "aggregate_fencer"):
                        try:
                            agg = CS.aggregate_fencer(cs, name); tv = pd.DataFrame([agg])
                        except Exception:
                            tv = None
                    if tv is None:
                        num = mine.select_dtypes("number").mean().to_frame("media").T; tv = num
            ccols = [c for c in ("clip_id", "year", "tournament_id", "opponent", "side", "left_score", "right_score", "touch", "won") if c in clips.columns]
            ct = clips.sort_values(["year", "tournament_id"], ascending=False)[ccols].head(300)
            if len(data.taxonomy()) and "cluster_name" in data.taxonomy().columns:
                ct = ct.merge(data.taxonomy()[["clip_id", "cluster_name"]], on="clip_id", how="left")
            return md, figp, ty, tr, ttype, tcountry, tv, ct, {"name": name}
        cand.change(show, inputs=[cand], outputs=[prof_md, fig, t_year, t_riv, t_type, t_country, t_video, clips_tbl, state])

        def pick(evt: gr.SelectData, df):
            try:
                row = df.iloc[evt.index[0]] if isinstance(evt.index, (list, tuple)) else df.iloc[int(evt.index)]
            except Exception:
                return None, ""
            cid = str(row["clip_id"]); p = data.video_path(cid)
            return p, f"`{cid}` — {row.get('tournament_id', '')} vs {row.get('opponent', '')} · marcador {row.get('left_score', '')}-{row.get('right_score', '')} · tocado {row.get('touch', '')}" + ("" if p else " · (video no disponible)")
        clips_tbl.select(pick, inputs=[clips_tbl], outputs=[video, vdesc])


def _tab_model(data: AppData):
    with gr.Tab("Modelo"):
        gr.Markdown("Carga un bundle (zip de `train.save_bundle`: modelo + normalizador + metadatos) y evalua sobre el indice actual.")
        with gr.Row():
            up = gr.File(label="bundle .zip", file_types=[".zip"]); path = gr.Textbox(label="o ruta a un bundle", value=data.bundle_zip or "")
        meta_md = gr.Markdown(); metrics = gr.JSON(label="metricas estratificadas en los clips del indice (test si hay split)")

        def load(f, p):
            src = f.name if f is not None else (p or None)
            if not src or not os.path.isfile(src):
                return "No hay bundle. Entrena en el notebook 2 o sube el zip.", {}
            model, meta = data.set_bundle(src)
            md = "### Metadatos del modelo\n\n" + "\n".join(f"- **{k}**: {str(v)[:300]}" for k, v in meta.items() if k not in ("feature_names",))
            rep = {}
            try:
                from . import train as TR
                idx = data.index()
                if len(idx) and data.npz_dir:
                    idx2 = idx.copy(); idx2["label_ok"] = idx2["touch"].isin(["left", "right"]); idx2["y"] = (idx2["touch"] == "right").astype(int)
                    tmp = os.path.join(data.work_dir, "index_web.csv"); idx2.to_csv(tmp, index=False)
                    split = "test" if ("split" in idx2.columns and (idx2["split"] == "test").sum() >= 5) else None
                    samples = TR.load_split(tmp, data.npz_dir, split, min_coverage=0.5)
                    rep = TR.report(model, samples, T_max=90); rep.pop("per_clip", None)
            except Exception as e:
                rep = {"error": repr(e)}
            return md, rep
        gr.Button("Cargar y evaluar").click(load, inputs=[up, path], outputs=[meta_md, metrics])


def _tab_data(data: AppData):
    with gr.Tab("Datos"):
        idx, man = data.index(), data.manifest()
        gr.Markdown(f"Manifiesto: **{len(man)}** clips ({int(man['label_ok'].sum()) if 'label_ok' in man.columns else '?'} coherentes) | procesados: **{len(idx)}**"
                    + (f" (ok {int(idx['status'].isin(['ok', 'cached']).sum())})" if len(idx) else ""))
        if len(idx):
            ok = idx[idx["status"].isin(["ok", "cached"])]
            with gr.Row():
                gr.Dataframe(ok.groupby("tournament_id").agg(clips=("clip_id", "size"), dos_luces=("n_valid_lights", lambda s: int((s == 2).sum())),
                                                                 cobertura=("coverage_L", "mean")).reset_index(), label="por torneo", interactive=False)
                A = _opt("analytics")
                if A is not None:
                    try:
                        gr.Dataframe(A.first_light_stats(idx), label="P(gana la primera luz | dt)", interactive=False)
                    except Exception:
                        pass
        if len(man):
            gr.Dataframe(man.groupby(["year", "flag"]).size().unstack(fill_value=0).reset_index(), label="manifiesto por ano y estado", interactive=False)


def build_app(data: AppData, title: str = "FENCINGLY v2 — arbitraje y analitica de florete"):
    assert gr is not None, "pip install gradio"
    footer = ""
    try:
        dvp = os.path.join(data.work_dir, "data_version.json")
        if os.path.isfile(dvp):
            from .dataset_update import footer_text
            footer = footer_text(json.load(open(dvp, encoding="utf-8")))
    except Exception:
        footer = ""
    with gr.Blocks(title=title) as app:
        gr.Markdown(f"# {title}" + (f"\n\n<sub>{footer}</sub>" if footer else ""))
        _tab_judge(data); _tab_taxonomy(data); _tab_fencers(data); _tab_model(data); _tab_data(data)
        if footer:
            gr.Markdown(f"<sub>{footer} · generado {time.strftime('%d/%m/%Y')}</sub>")
    return app
