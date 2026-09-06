"""typology.py -- TIPOLOGIA de tiradores de florete por estilo (metadatos de asaltos) + fisico (FIE) [+ video si >= 30 clips].

Hombres y mujeres se modelan POR SEPARADO (estandarizacion, PCA/UMAP, k-means con k por silhouette, nombres de cluster).

Uso:
    from typology import Typology
    T = Typology.build(man)                   # o Typology.load() si ya existe out/typology_*.csv
    T.fencer_type("Alice Volpi")              -> dict(cluster, cluster_name, gender, z-scores, descriptores)
    T.similar_fencers("Alice Volpi", k=5)     -> DataFrame de vecinos (mismo genero) en el espacio estandarizado
    T.summary()                               -> dict por genero: k, silhouette, clusters con nombre, tamano y ejemplos

Rasgos por tirador (>= MIN_TOUCHES tocados):
  (a) metadatos (fencer_stats.population_stats): % tocados, rachosidad/resiliencia (lifts), arranque-cierre, presion,
      remontadas/derrumbes, rachas propias/concedidas, marca primero, % victorias por detras a mitad;
  (b) FIE (fie_attributes.csv de fie_fetch.py): altura (cm), edad, mano (zurdo=1);
  (c) video (clipstats_all.csv; solo tiradores con >= MIN_CLIPS clips): distancia de preparacion, velocidad pico, iniciativa,
      terreno ganado, % parada, % fondo, % acciones de ataque. Como casi nadie llega a 20 clips, el video NO entra en el
      clustering (seria NaN para el 99%): se guarda como rasgos descriptivos (`video_traits`) y matiza el nombre del tipo.
Los valores ausentes (altura, sobre todo) se imputan a la mediana del genero (z=0) y se anota `height_known`.
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("FENCINGLY_WORK", "work"))
from . import fencer_stats as FS  # noqa: E402
from . import clip_stats as CS  # noqa: E402

OUT = WORK / "typology"
FIE_ATTR = WORK / "fie_attributes.csv"
CLIPSTATS = WORK / "clip_stats.csv"
MIN_TOUCHES = 100
MIN_CLIPS = 30
STATISTICS_SCHEMA = "bout-evidence-v2-descriptive"

# rasgo -> (etiqueta corta, descriptor si z alto, descriptor si z bajo, es 'fisico')
META_FEATURES = {
    "touch_win_pct": ("% puntos observados", "mayor cuota de puntos", "menor cuota de puntos", False),
    "lift_after_score": ("puntos tras puntuar", "más puntos tras puntuar", "menos puntos tras puntuar", False),
    "lift_after_concede": ("puntos tras recibir", "más puntos tras recibir", "menos puntos tras recibir", False),
    "lift_after_2conceded": ("puntos tras dos recibidos", "más puntos tras dos recibidos", "menos puntos tras dos recibidos", False),
    "start_minus_close": ("inicio-cierre", "mayor cuota al inicio", "mayor cuota al cierre", False),
    "press_share": ("tanteos ajustados", "mayor cuota en tanteos ajustados", "menor cuota en tanteos ajustados", False),
    "comeback_rate": ("remontadas observadas", "más remontadas registradas", "menos remontadas registradas", False),
    "collapse_rate": ("ventajas perdidas", "más ventajas perdidas", "menos ventajas perdidas", False),
    "streak_own_mean": ("racha propia", "rachas propias más largas", "rachas propias más cortas", False),
    "streak_opp_mean": ("racha concedida", "rachas concedidas más largas", "rachas concedidas más cortas", False),
    "first_scorer_pct": ("primer punto", "marca primero más veces", "marca primero menos veces", False),
    "win_pct_behind_mid": ("victorias desde desventaja", "más victorias desde desventaja", "menos victorias desde desventaja", False),
    "height": ("altura", "mayor altura registrada", "menor altura registrada", True),
    "age": ("edad", "mayor edad", "menor edad", True),
    "left_hand": ("zurdo", "zurdo", "", True),
}
VIDEO_FEATURES = {
    "dist_prep_m": ("distancia", "de larga distancia", "de corta distancia"),
    "v_peak_fwd_ms": ("velocidad", "explosivo", "pausado"),
    "initiative_rate": ("iniciativa", "atacante", "contra-tiempo defensivo"),
    "ground_gained_m": ("terreno", "gana terreno", "cede terreno"),
    "parry_rate": ("paradas", "parada-respuesta", ""),
    "lunge_rate": ("fondos", "de fondo", ""),
    "attack_share": ("acciones de ataque", "ofensivo", "defensivo"),
}
CLUSTER_FEATURES = ["touch_win_pct", "lift_after_score", "lift_after_concede", "lift_after_2conceded", "start_minus_close",
                    "press_share", "comeback_rate", "collapse_rate", "streak_own_mean", "streak_opp_mean", "first_scorer_pct",
                    "win_pct_behind_mid", "height", "age", "left_hand"]
GENDER_ES = {"F": "mujeres", "M": "hombres"}


# ------------------------------------------------------------------------------------------------------ carga de rasgos
def load_fie_attributes(path: Path = FIE_ATTR) -> pd.DataFrame:
    if not Path(path).exists():
        warnings.warn(f"no existe {path}; ejecuta fie_fetch.py"); return pd.DataFrame(columns=["dataset_name"]).set_index("dataset_name")
    a = pd.read_csv(path)
    a["height"] = pd.to_numeric(a["height"], errors="coerce")
    a.loc[(a.height < 140) | (a.height > 215), "height"] = np.nan
    a["age"] = pd.to_numeric(a["age"], errors="coerce")
    return a.set_index("dataset_name")


def load_clipstats(path: Path = CLIPSTATS) -> pd.DataFrame | None:
    return pd.read_csv(path, low_memory=False) if Path(path).exists() else None


def video_traits(cs: pd.DataFrame | None, name: str, min_clips: int = MIN_CLIPS) -> dict | None:
    """Rasgos de video de un tirador (None si no llega a min_clips)."""
    if cs is None:
        return None
    d = cs[cs.fencer_name == name]
    if len(d) < min_clips:
        return None
    agg = CS.aggregate_fencer(cs, name)
    acts = d["action_type"].dropna().astype(str)
    attack = acts.str.contains("ataque|flecha|remise|contraataque|contra-ataque|contra_ataque", case=False, regex=True)
    dist = acts.value_counts(normalize=True).round(3).to_dict()
    agg.update(attack_share=float(attack.mean()) if len(acts) else None, action_dist=dist,
               zone_touch=d["zone_touch"].value_counts(normalize=True).round(3).to_dict() if "zone_touch" in d else {},
               scored_rate=agg.get("scored_rate"), n_clips=int(len(d)))
    return agg


def feature_table(man: pd.DataFrame, fie: pd.DataFrame | None = None, min_touches: int = MIN_TOUCHES) -> pd.DataFrame:
    """Fila por tirador: rasgos de metadatos + FIE (gender, height, age, left_hand, country)."""
    pop = FS.population_stats(man, min_touches).copy()
    fie = load_fie_attributes() if fie is None else fie
    pop["start_minus_close"] = pop["start_share"] - pop["close_share"]
    for c in ("height", "age", "gender", "country", "hand", "fie_id", "date"):
        pop[c] = fie[c].reindex(pop.index).values if c in fie.columns else np.nan
    pop["left_hand"] = pop["hand"].map({"L": 1.0, "R": 0.0})
    pop["height_known"] = pop["height"].notna()
    pop["gender"] = pop["gender"].where(pop["gender"].isin(["F", "M"]), None)
    # genero de reserva desde el manifiesto (columna gender del JSON: 'male'/'female'), por mayoria de clips del tirador
    if "gender" in man.columns:
        g = man["gender"].astype(str).str.lower().str[0].map({"f": "F", "w": "F", "m": "M"})
        both = pd.concat([pd.DataFrame({"n": man["fotl_name"], "g": g}), pd.DataFrame({"n": man["fotr_name"], "g": g})]).dropna()
        gmap = both.groupby("n")["g"].agg(lambda x: x.value_counts().index[0])
        gen = pop["gender"].astype(object)
        miss = gen.isna()
        gen[miss] = gmap.reindex(pop.index[miss]).values
        pop["gender"] = gen.astype(object)
    pop["weapon"] = None
    if "weapon" in man:
        both = pd.concat([man[[side, "weapon"]].rename(columns={side: "name"}) for side in ("fotl_name", "fotr_name")]).dropna()
        weapons = both.groupby("name")["weapon"].agg(lambda values: values.iloc[0] if values.nunique() == 1 else "mixed")
        pop["weapon"] = weapons.reindex(pop.index)
    return pop


# ------------------------------------------------------------------------------------------------------ modelo por genero
def _standardize(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    mu, sd = X.mean(), X.std(ddof=0).replace(0, 1.0)
    Z = ((X - mu) / sd).fillna(0.0)
    return Z, mu, sd


def _choose_k(Z: np.ndarray, ks=range(2, 7), seed: int = 0) -> tuple[int, dict, dict]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    sil, bic = {}, {}
    for k in ks:
        if k >= len(Z):
            break
        lab = KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
        sil[k] = float(silhouette_score(Z, lab))
        bic[k] = float(GaussianMixture(k, covariance_type="diag", random_state=seed, n_init=2).fit(Z).bic(Z))
    if not sil:                       # muy pocos tiradores: un solo grupo
        return 1, {1: float("nan")}, {}
    best = max(sil, key=sil.get)
    return best, sil, bic


def _name_cluster(zmean: pd.Series, feats: dict, n_adj: int = 3, thr: float = 0.35, phys_ok: set | None = None) -> tuple[str, list[str]]:
    """Nombre legible a partir de los rasgos con |z medio| mayor (descriptores en espanol).
    Formato: '<estilo 1>, <estilo 2> · <fisico>' (el fisico solo si el rasgo esta suficientemente cubierto: phys_ok)."""
    desc = []
    for f, z in zmean.reindex(zmean.abs().sort_values(ascending=False).index).items():
        if f not in feats or not np.isfinite(z) or abs(z) < thr:
            continue
        if feats[f][3] and phys_ok is not None and f not in phys_ok:
            continue
        lab = feats[f][1] if z > 0 else feats[f][2]
        if lab:
            desc.append((f, lab, float(z)))
    if not desc:
        return "sin contrastes claros", []
    style = [d for d in desc if not feats[d[0]][3]]
    phys = [d for d in desc if feats[d[0]][3]]
    head = style[:2] if style else desc[:1]
    name = ", ".join(d[1] for d in head)
    if phys[:2]:
        name += " · " + " y ".join(d[1] for d in phys[:2])
    return name.strip(), [f"{d[1]} ({feats[d[0]][0]} z={d[2]:+.2f})" for d in desc[:n_adj + 2]]


class Typology:
    def __init__(self, table: pd.DataFrame, models: dict, cs: pd.DataFrame | None = None):
        self.table = table            # fila por tirador (rasgos + gender + cluster + cluster_name + pc1/pc2/umap)
        self.models = models          # por genero: dict(k, silhouette, bic, mu, sd, centers(z), names, pca, cluster_profiles)
        self.cs = cs

    # ---------------------------------------------------------------- construccion
    @classmethod
    def build(cls, man: pd.DataFrame, fie: pd.DataFrame | None = None, cs: pd.DataFrame | None = None, use_umap: bool = True,
              seed: int = 0, save: bool = True) -> "Typology":
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        t0 = time.time()
        cs = load_clipstats() if cs is None else cs
        tab = feature_table(man, fie)
        tab["cluster"] = -1; tab["cluster_name"] = None
        for c in ("pc1", "pc2", "umap1", "umap2"):
            tab[c] = np.nan
        models = {}
        for g in ("F", "M"):
            sub = tab[tab.gender == g]
            if len(sub) < 4:
                warnings.warn(f"tipologia {g}: solo {len(sub)} tiradores con >= {MIN_TOUCHES} tocados; se omite el grupo")
                continue
            X = sub[CLUSTER_FEATURES].astype(float)
            Z, mu, sd = _standardize(X)
            k, sil, bic = _choose_k(Z.to_numpy(), seed=seed)
            km = KMeans(k, n_init=20, random_state=seed).fit(Z.to_numpy())
            lab = km.labels_
            # ordenar clusters por tamano descendente para ids estables
            order = pd.Series(lab).value_counts().index.tolist()
            remap = {old: new for new, old in enumerate(order)}
            lab = np.array([remap[l] for l in lab])
            pca = PCA(2, random_state=seed).fit(Z.to_numpy())
            pcs = pca.transform(Z.to_numpy())
            tab.loc[sub.index, ["pc1", "pc2"]] = pcs
            if use_umap:
                try:
                    import umap  # type: ignore
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        emb = umap.UMAP(n_components=2, n_neighbors=min(15, len(Z) - 1), min_dist=0.3, random_state=seed).fit_transform(Z.to_numpy())
                    tab.loc[sub.index, ["umap1", "umap2"]] = emb
                except Exception as e:  # noqa: BLE001
                    warnings.warn(f"umap no disponible ({e!r}); solo PCA")
            tab.loc[sub.index, "cluster"] = lab
            prof = Z.groupby(lab).mean()
            names, descs = {}, {}
            for c in range(k):
                # rasgos fisicos solo si >= 40% del cluster los tiene informados (la altura FIE es escasa)
                grp = sub[lab == c]
                phys_ok = {f for f in ("height", "age", "left_hand") if grp[f].notna().mean() >= 0.4}
                nm, ds = _name_cluster(prof.loc[c], META_FEATURES, phys_ok=phys_ok)
                names[c], descs[c] = nm, ds
            # nombres duplicados -> anadir rasgo extra
            seen = {}
            for c, nm in list(names.items()):
                if nm in seen:
                    extra = [d for d in descs[c] if d.split(" (")[0] not in nm]
                    names[c] = nm + (" / " + extra[0].split(" (")[0] if extra else f" ({c})")
                seen[nm] = c
            tab.loc[sub.index, "cluster_name"] = [names[l] for l in lab]
            models[g] = dict(k=k, silhouette=sil, bic=bic, mu=mu, sd=sd, centers=pd.DataFrame(km.cluster_centers_, columns=CLUSTER_FEATURES).iloc[order].reset_index(drop=True),
                             names=names, descriptors=descs, pca=pca, explained=pca.explained_variance_ratio_.tolist(),
                             cluster_profiles=prof, sizes=pd.Series(lab).value_counts().sort_index().to_dict(), n=int(len(sub)))
        tab["n_clips"] = tab.index.map(lambda n: int((cs.fencer_name == n).sum()) if cs is not None else 0)
        T = cls(tab, models, cs)
        from .evidence_metrics import frame_signature
        T.data_signature = frame_signature(man)
        T.elapsed_s = round(time.time() - t0, 1)
        if save:
            T.save()
        return T

    # ---------------------------------------------------------------- persistencia (para matchup / card sin recalcular)
    def save(self, out: Path = OUT):
        out.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(out / "typology_table.csv")
        js = {}
        for g, m in self.models.items():
            js[g] = dict(k=m["k"], silhouette=m["silhouette"], bic=m["bic"], names=m["names"], descriptors=m["descriptors"], sizes=m["sizes"], n=m["n"],
                         explained=m["explained"], mu=m["mu"].to_dict(), sd=m["sd"].to_dict(),
                         cluster_profiles=m["cluster_profiles"].round(3).to_dict(orient="index"),
                         examples={int(c): self.table[(self.table.gender == g) & (self.table.cluster == c)].sort_values("touches", ascending=False).index[:6].tolist() for c in m["names"]})
            m["cluster_profiles"].round(3).to_csv(out / f"cluster_profiles_{g}.csv")
        (out / "typology.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        meta = {"statistics_schema": STATISTICS_SCHEMA, "data_signature": getattr(self, "data_signature", None),
                "interpretation": "retrospective_similarity_not_prediction"}
        (out / "typology_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, out: Path = OUT, expected_signature: str | None = None) -> "Typology":
        out = Path(out)
        metadata_path = out / "typology_meta.json"
        if not metadata_path.is_file():
            raise ValueError("Tipología sin versión de estadísticas: reconstruir antes de compararla")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("statistics_schema") != STATISTICS_SCHEMA or (expected_signature is not None and metadata.get("data_signature") != expected_signature):
            raise ValueError("Tipología obsoleta para estos datos o formato de estadísticas")
        tab = pd.read_csv(out / "typology_table.csv", index_col=0)
        js = json.loads((out / "typology.json").read_text(encoding="utf-8"))
        models = {}
        for g, m in js.items():
            models[g] = dict(k=m["k"], silhouette={int(k): v for k, v in m["silhouette"].items()}, bic=m["bic"], names={int(k): v for k, v in m["names"].items()},
                             descriptors={int(k): v for k, v in m["descriptors"].items()}, sizes={int(k): v for k, v in m["sizes"].items()}, n=m["n"], explained=m["explained"],
                             mu=pd.Series(m["mu"]), sd=pd.Series(m["sd"]), cluster_profiles=pd.DataFrame(m["cluster_profiles"]).T.rename(index=int), examples=m["examples"])
        result = cls(tab, models, load_clipstats())
        result.data_signature = metadata.get("data_signature")
        return result

    # ---------------------------------------------------------------- consultas
    def _row(self, name: str) -> pd.Series:
        if name in self.table.index:
            return self.table.loc[name]
        from fencingly_v2.data_source import norm_name
        q = norm_name(name)
        hits = [n for n in self.table.index if norm_name(n) == q] or [n for n in self.table.index if all(t in norm_name(n) for t in q.split())]
        if not hits:
            raise KeyError(f"{name!r} no esta en la tipologia (necesita >= {MIN_TOUCHES} tocados y genero conocido)")
        return self.table.loc[hits[0]]

    def zscores(self, name: str) -> pd.Series:
        r = self._row(name); m = self.models[r.gender]
        return ((r[CLUSTER_FEATURES].astype(float) - m["mu"]) / m["sd"]).fillna(0.0)

    def fencer_type(self, name: str) -> dict:
        r = self._row(name); m = self.models[r.gender]
        z = self.zscores(name)
        own = [(META_FEATURES[f][1] if v > 0 else META_FEATURES[f][2]) for f, v in z.reindex(z.abs().sort_values(ascending=False).index).items()
               if abs(v) >= 0.6 and (f != "height" or bool(r.height_known)) and (META_FEATURES[f][1] if v > 0 else META_FEATURES[f][2])][:4]
        vt = video_traits(self.cs, r.name)
        vdesc = []
        if vt:
            # descriptores de video frente a la poblacion de clips (medias de todos los tiradores con clips)
            for f, (lab, hi, lo) in VIDEO_FEATURES.items():
                v = vt.get(f)
                if v is None or self.cs is None or f not in self.cs.columns and f != "attack_share":
                    continue
                if f == "attack_share":
                    ref = self.cs["action_type"].astype(str).str.contains("ataque|flecha|remise|contra", case=False, regex=True).mean()
                else:
                    ref = pd.to_numeric(self.cs[f], errors="coerce").mean()
                if ref is None or not np.isfinite(ref) or ref == 0:
                    continue
                rel = (v - ref) / abs(ref)
                if abs(rel) >= 0.15:
                    d = hi if rel > 0 else lo
                    if d:
                        vdesc.append(d)
        return dict(name=r.name, gender=r.gender, cluster=int(r.cluster), cluster_name=r.cluster_name, cluster_size=m["sizes"].get(int(r.cluster)),
                    own_descriptors=own, video_descriptors=vdesc, video_traits=vt, zscores=z.round(2).to_dict(),
                    height=None if pd.isna(r.height) else float(r.height), age=None if pd.isna(r.age) else int(r.age), hand=r.hand if isinstance(r.hand, str) else None,
                    country=r.country if isinstance(r.country, str) else None, touches=int(r.touches), n_bouts=int(r.n_bouts), n_clips=int(r.n_clips))

    def similar_fencers(self, name: str, k: int = 5, features: list[str] | None = None) -> pd.DataFrame:
        """Vecinos retrospectivos por rasgos observados comunes; exige cobertura suficiente y arma compatible si consta."""
        r = self._row(name); g = r.gender; m = self.models[g]
        feats = features or CLUSTER_FEATURES
        feats = [f for f in feats if f in m["mu"] and pd.notna(m["mu"][f]) and pd.notna(m["sd"][f])]
        sub = self.table[(self.table.gender == g) & (self.table.index != r.name)]
        if "weapon" in self.table and pd.notna(r.get("weapon")):
            sub = sub[sub.weapon.eq(r.weapon) & sub.weapon.ne("mixed")]
        Z = (sub[feats].astype(float) - m["mu"][feats]) / m["sd"][feats].replace(0, np.nan)
        z0 = (r[feats].astype(float) - m["mu"][feats]) / m["sd"][feats].replace(0, np.nan)
        shared = Z.notna() & z0.notna()
        count = shared.sum(axis=1)
        minimum = max(1, int(math.ceil(len(feats) * 0.6)))
        d = np.sqrt(((Z - z0) ** 2).where(shared).sum(axis=1) * len(feats) / count.where(count >= minimum))
        out = sub.assign(distance=d, n_shared_features=count, feature_coverage=count / len(feats))
        out = out[out.distance.notna()].sort_values("distance", kind="stable").head(k)
        cols = ["distance", "n_shared_features", "feature_coverage", "cluster", "cluster_name", "touches", "touch_win_pct", "height", "age", "hand", "country"]
        return out[cols]

    def summary(self) -> dict:
        s = {}
        for g, m in self.models.items():
            s[g] = dict(n_fencers=m["n"], k=m["k"], silhouette=m["silhouette"], bic=m.get("bic"), pca_explained=m["explained"],
                        clusters=[dict(id=c, name=m["names"][c], size=m["sizes"][c], descriptors=m["descriptors"][c],
                                       examples=self.table[(self.table.gender == g) & (self.table.cluster == c)].sort_values("touches", ascending=False).index[:6].tolist())
                                  for c in sorted(m["names"])])
        return s

    # ---------------------------------------------------------------- figuras
    def plot(self, gender: str, out_png: Path | None = None, space: str = "pca", label_top: int = 12):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sub = self.table[self.table.gender == gender]
        m = self.models[gender]
        x, y = (sub.pc1, sub.pc2) if space == "pca" or sub.umap1.isna().all() else (sub.umap1, sub.umap2)
        fig, ax = plt.subplots(figsize=(9, 7))
        cmap = plt.get_cmap("tab10")
        for c in sorted(m["names"]):
            mk = sub.cluster == c
            ax.scatter(x[mk], y[mk], s=18 + 0.06 * sub.touches[mk], color=cmap(c), alpha=0.75, edgecolor="white", linewidth=0.5,
                       label=f"{c}: {m['names'][c]} (n={int(mk.sum())})")
        for n in sub.sort_values("touches", ascending=False).index[:label_top]:
            ax.annotate(n, (x[n], y[n]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ttl = f"Tipologia florete {GENDER_ES[gender]} - {len(sub)} tiradores, k={m['k']} (silhouette {m['silhouette'][m['k']]:.2f})"
        if space == "pca":
            ax.set_xlabel(f"PC1 ({100 * m['explained'][0]:.0f}%)"); ax.set_ylabel(f"PC2 ({100 * m['explained'][1]:.0f}%)")
        else:
            ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
        ax.set_title(ttl, fontsize=11); ax.legend(fontsize=7, loc="best"); ax.grid(alpha=0.25)
        fig.tight_layout()
        if out_png:
            fig.savefig(out_png, dpi=120)
        return fig


def typology_markdown(T: Typology) -> str:
    L = ["# Tipologia de tiradores (florete)", ""]
    for g, s in T.summary().items():
        L += [f"## {GENDER_ES[g].capitalize()} - {s['n_fencers']} tiradores, k={s['k']} (silhouette por k: " +
              ", ".join(f"{k}:{v:.2f}" for k, v in s["silhouette"].items()) + f"; PCA 2D explica {100 * sum(s['pca_explained']):.0f}%)", ""]
        L += ["| id | tipo | n | rasgos que lo definen (z medio) | ejemplos (mas tocados) |", "|---|---|---|---|---|"]
        for c in s["clusters"]:
            L.append(f"| {c['id']} | **{c['name']}** | {c['size']} | {'; '.join(c['descriptors'])} | {', '.join(c['examples'])} |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    man = FS.load_manifest(WORK / "manifest_foil.csv")
    T = Typology.build(man)
    print(f"tipologia construida en {T.elapsed_s}s")
    OUT.mkdir(exist_ok=True)
    for g in ("F", "M"):
        T.plot(g, OUT / f"clusters_{g}_pca.png", "pca")
        if not T.table.umap1.isna().all():
            T.plot(g, OUT / f"clusters_{g}_umap.png", "umap")
    (OUT / "typology.md").write_text(typology_markdown(T), encoding="utf-8")
    print(typology_markdown(T))
    for n in ("Alice Volpi", "Lee Kiefer", "Alessio Foconi"):
        try:
            ft = T.fencer_type(n)
            print(n, "->", ft["cluster_name"], "|", ft["own_descriptors"], "| video:", ft["video_descriptors"])
            print(T.similar_fencers(n).to_string())
        except KeyError as e:
            print(e)
