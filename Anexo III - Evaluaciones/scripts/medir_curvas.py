from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

from propia.ml import ensamble  # noqa: E402
from propia.ml.champion import N_BAG, PARAMS  # noqa: E402
from propia.ml.cotizador.features import gallery_means, vis_matrix  # noqa: E402
from propia.ml.dataset import (add_cubierta_features, add_zonal_features, alcance, assign_groups,  # noqa: E402
                               grouped_stratified_split, load_frame, make_xy, ratios_cubierta)

ELEGIDOS = {"pca_k": 16, "profundidad": 8, "arboles": N_BAG, "vecinos": "15+50", "tasa": 0.03,
            "particion": 0.2, "cuantiles": "p20-p80"}
VALORES = {
    "pca_k": [0, 2, 4, 8, 16, 32, 64],
    "profundidad": [3, 4, 5, 6, 7, 8, 10, 12],
    "arboles": [1, 2, 3, 5, 8, 10],
    "vecinos": [(5,), (15,), (50,), (5, 15), (15, 50), (5, 15, 50), (25, 100), (50, 150)],
    "tasa": [0.01, 0.03, 0.1, 0.3],
}
PARTICIONES = [0.1, 0.15, 0.2, 0.25, 0.3]
NIVELES = [(0.25, 0.75), (0.2, 0.8), (0.15, 0.85), (0.1, 0.9), (0.05, 0.95)]
PCA_MAX = 64
B = 2000


def ape(pred_log, true_log) -> np.ndarray:
    p, t = 10 ** np.asarray(pred_log, float), 10 ** np.asarray(true_log, float)
    return np.abs(p - t) / t * 100


class Bloque:
    """Todo lo que un bloque de la validación cruzada aprende de sus datos, calculado una vez."""

    def __init__(self, df: pd.DataFrame, grupos: pd.Series, X_full: pd.DataFrame, M: np.ndarray,
                 es_bloque: np.ndarray, seed: int):
        self.df, self.es_bloque = df, es_bloque
        tr = ~es_bloque
        es_val = grouped_stratified_split(df[tr], test_size=0.15, seed=seed).to_numpy()
        self.val = np.zeros(len(df), bool)
        self.val[np.where(tr)[0][es_val]] = True
        self.fit = tr & ~self.val
        es_b = pd.Series(es_bloque, index=df.index)
        self.zonal = add_zonal_features(df, es_b, grupos, ks=(5, 15, 25, 50, 100, 150))
        self.base = add_cubierta_features(X_full, df, ratios_cubierta(df, pd.Series(tr, index=df.index)))
        media = np.nan_to_num(np.nanmean(M[tr], axis=0))
        Mi = np.where(np.isnan(M), media, M)
        sc = StandardScaler().fit(Mi[tr])
        # las componentes de una PCA son anidadas: las primeras k de la de 64 son la PCA de k
        self.vis = PCA(n_components=PCA_MAX, random_state=0).fit(sc.transform(Mi[tr])).transform(sc.transform(Mi))
        self.area = pd.to_numeric(df["area_total"], errors="coerce").to_numpy(float)

    def X(self, pca_k: int = 16, vecinos: tuple = (15, 50)) -> pd.DataFrame:
        z = self.zonal[[f"zona_usd_m2_k{k}" for k in vecinos]]
        # el rasgo de mercado usa la vecindad más amplia del conjunto (en el campeón, k50)
        prod = self.zonal[f"zona_usd_m2_k{max(vecinos)}"].to_numpy(float) * self.area
        merc = pd.Series(np.log10(np.where(prod > 0, prod, np.nan)), index=self.df.index, name="log10_mercado")
        partes = [self.base, z, merc]
        if pca_k:
            partes.append(pd.DataFrame(self.vis[:, :pca_k], columns=[f"vis_{i}" for i in range(pca_k)],
                                       index=self.df.index))
        return pd.concat(partes, axis=1)


def predecir(b: Bloque, y: np.ndarray, X: pd.DataFrame, params: dict, n_bag: int = 1, semilla: int = 42) -> np.ndarray:
    m = ensamble.entrenar(params, X[b.fit], y[b.fit], n=n_bag, semilla=semilla, eval_set=[(X[b.val], y[b.val])])
    return m.predict(X[b.es_bloque])


def curva_cv(nombre: str, bloques: list[Bloque], y_tr: np.ndarray, hilos: int) -> list[dict]:
    puntos = []
    for v in VALORES[nombre]:
        t0 = time.time()
        params = {**PARAMS, "n_jobs": hilos}
        oof = np.full(len(y_tr), np.nan)
        for b in bloques:
            if nombre == "pca_k":
                X, nb = b.X(pca_k=v), 1
            elif nombre == "vecinos":
                X, nb = b.X(vecinos=v), 1
            elif nombre == "arboles":
                X, nb = b.X(), v
            elif nombre == "profundidad":
                X, nb, params = b.X(), 1, {**params, "max_depth": v}
            elif nombre == "tasa":
                X, nb, params = b.X(), 1, {**params, "learning_rate": v, "n_estimators": int(3000 * 0.03 / v) + 300}
            oof[b.es_bloque] = predecir(b, y_tr, X, params, n_bag=nb)
        e = ape(oof, y_tr)
        por_bloque = [float(np.median(e[b.es_bloque])) for b in bloques]
        etiqueta = "+".join(map(str, v)) if isinstance(v, tuple) else v
        puntos.append({"valor": etiqueta, "medape_cv": round(float(np.median(e)), 2),
                       "desvio_entre_bloques": round(float(np.std(por_bloque, ddof=1)), 2),
                       "segundos": round(time.time() - t0, 1)})
        print(f"   {nombre} = {etiqueta!s:10} MedAPE CV {puntos[-1]['medape_cv']:6.2f}% "
              f"(±{puntos[-1]['desvio_entre_bloques']:.2f} entre bloques, {puntos[-1]['segundos']:.0f} s)", flush=True)
    return puntos


def curva_particion(df, grupos, X_full, M, y, hilos) -> list[dict]:
    """Error medido y ancho de su intervalo según la fracción de prueba, sobre 4 semillas."""
    rng = np.random.default_rng(0)
    puntos = []
    for frac in PARTICIONES:
        meds, anchos, n_tests = [], [], []
        for s in (42, 43, 44, 45):
            es_test = grouped_stratified_split(df, test_size=frac, seed=s).to_numpy()
            b = Bloque(df, grupos, X_full, M, es_test, seed=s + 1)
            e = ape(predecir(b, y, b.X(), {**PARAMS, "n_jobs": hilos}), y[es_test])
            idx = rng.integers(0, len(e), size=(B, len(e)))
            lo, hi = np.percentile(np.median(e[idx], axis=1), [2.5, 97.5])
            meds.append(float(np.median(e)))
            anchos.append(float(hi - lo))
            n_tests.append(int(es_test.sum()))
        puntos.append({"fraccion_prueba": frac, "n_prueba_medio": int(np.mean(n_tests)),
                       "n_entrenamiento_medio": int(len(df) - np.mean(n_tests)),
                       "medape_media": round(float(np.mean(meds)), 2),
                       "medape_desvio_entre_semillas": round(float(np.std(meds, ddof=1)), 2),
                       "ancho_ic95_medio_pp": round(float(np.mean(anchos)), 2)})
        p = puntos[-1]
        print(f"   prueba {frac:.0%}: n_prueba {p['n_prueba_medio']}, MedAPE {p['medape_media']:.2f}% "
              f"±{p['medape_desvio_entre_semillas']:.2f}, ancho del IC95 {p['ancho_ic95_medio_pp']:.2f} pp", flush=True)
    return puntos


def curva_cuantiles(df, grupos, X_full, M, y, hilos) -> list[dict]:
    """Cobertura y ancho del rango para varios niveles, con calibración conformal (como el servible)."""
    es_test = grouped_stratified_split(df, seed=42).to_numpy()
    b = Bloque(df, grupos, X_full, M, es_test, seed=43)
    X = b.X()
    tr_idx = np.where(~es_test)[0]
    es_cal = grouped_stratified_split(df.iloc[tr_idx], test_size=0.15, seed=49).to_numpy()
    cal = np.zeros(len(df), bool)
    cal[tr_idx[es_cal]] = True
    resto = ~es_test & ~cal
    r_idx = np.where(resto)[0]
    es_v = grouped_stratified_split(df.iloc[r_idx], test_size=0.15, seed=43).to_numpy()
    val = np.zeros(len(df), bool)
    val[r_idx[es_v]] = True
    fit = resto & ~val
    central = ensamble.entrenar({**PARAMS, "n_jobs": hilos}, X[fit], y[fit], n=N_BAG, semilla=42,
                                eval_set=[(X[val], y[val])]).predict(X[es_test])
    tipo_te = df["tipo"].to_numpy()[es_test]
    real = 10 ** y[es_test]
    puntos = []
    for a_lo, a_hi in NIVELES:
        qs = []
        for a in (a_lo, a_hi):
            p = {**PARAMS, "n_jobs": hilos, "objective": "reg:quantileerror", "quantile_alpha": a,
                 "eval_metric": "quantile"}
            m = XGBRegressor(**p)
            m.fit(X[fit], y[fit], eval_set=[(X[val], y[val])], verbose=False)
            qs.append(m)
        lo_c, hi_c = qs[0].predict(X[cal]), qs[1].predict(X[cal])
        exceso = np.maximum(lo_c - y[cal], y[cal] - hi_c)
        n = len(exceso)
        objetivo = a_hi - a_lo
        ens = float(np.quantile(exceso, min(1.0, np.ceil((n + 1) * objetivo) / n)))
        crudo_lo, crudo_hi = qs[0].predict(X[es_test]), qs[1].predict(X[es_test])
        lo, hi = 10 ** (crudo_lo - ens), 10 ** (crudo_hi + ens)
        lo, hi = np.minimum(lo, 10 ** central), np.maximum(hi, 10 ** central)
        dentro = (real >= lo) & (real <= hi)
        dentro_crudo = (real >= 10 ** crudo_lo) & (real <= 10 ** crudo_hi)
        ancho = (hi - lo) / 10 ** central * 100
        fila = {"nivel": f"p{int(a_lo*100)}-p{int(a_hi*100)}", "cobertura_objetivo": round(objetivo * 100),
                "cobertura_sin_calibrar": round(float(dentro_crudo.mean() * 100), 1),
                "cobertura": round(float(dentro.mean() * 100), 1), "ancho_mediano_pct": round(float(np.median(ancho)), 1),
                "por_tipo": {}}
        for t in ("Casa", "Departamento", "PH"):
            mt = tipo_te == t
            if mt.sum() >= 20:
                fila["por_tipo"][t] = {"n": int(mt.sum()), "cobertura": round(float(dentro[mt].mean() * 100), 1),
                                       "ancho_mediano_pct": round(float(np.median(ancho[mt])), 1)}
        puntos.append(fila)
        print(f"   {fila['nivel']}: objetivo {fila['cobertura_objetivo']}%, sin calibrar {fila['cobertura_sin_calibrar']}%, "
              f"calibrado {fila['cobertura']}%, ancho {fila['ancho_mediano_pct']}%  {fila['por_tipo']}", flush=True)
    return puntos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", nargs="*", default=None)
    ap.add_argument("--hilos", type=int, default=12)
    ap.add_argument("--salida", default=None)
    args = ap.parse_args()
    salida = Path(args.salida or ("data/processed/curvas_la_plata.json" if alcance() == "la_plata"
                                  else "data/processed/curvas.json"))
    previo = json.loads(salida.read_text(encoding="utf-8")) if salida.exists() else {}
    curvas = previo.get("curvas", {})

    df = load_frame()
    grupos = assign_groups(df)
    X_full, y_s = make_xy(df, "full")
    y = y_s.to_numpy(float)
    M = vis_matrix(df, gallery_means())
    todas = list(VALORES) + ["particion", "cuantiles"]
    pedidas = args.solo or todas
    print(f"alcance {alcance()} | corpus {len(df)} filas | curvas {pedidas}", flush=True)

    cv = [n for n in pedidas if n in VALORES]
    if cv:
        es_test = grouped_stratified_split(df, seed=42).to_numpy()
        df_tr = df[~es_test].reset_index(drop=True)
        g_tr = grupos[~es_test].reset_index(drop=True)
        X_tr = X_full[~es_test].reset_index(drop=True)
        bloques = [Bloque(df_tr, g_tr, X_tr, M[~es_test], np.isin(np.arange(len(df_tr)), te_idx), seed=100 + i)
                   for i, (_, te_idx) in enumerate(GroupKFold(n_splits=5).split(df_tr, groups=g_tr))]
        print(f"validación cruzada: {len(df_tr)} filas de entrenamiento en 5 bloques agrupados", flush=True)
        for n in cv:
            print(f"curva {n} (elegido: {ELEGIDOS[n]})", flush=True)
            curvas[n] = {"elegido": ELEGIDOS[n], "metodo": "validación cruzada agrupada de 5 bloques en entrenamiento",
                         "puntos": curva_cv(n, bloques, y[~es_test], args.hilos)}
            salida.write_text(json.dumps({"curvas": curvas}, ensure_ascii=False, indent=1), encoding="utf-8")
    if "particion" in pedidas:
        print("curva particion (elegido: 20% a prueba)", flush=True)
        curvas["particion"] = {"elegido": 0.2, "metodo": "4 semillas por fracción; bootstrap B=2000 del MedAPE de prueba",
                               "puntos": curva_particion(df, grupos, X_full, M, y, args.hilos)}
    if "cuantiles" in pedidas:
        print("curva cuantiles (elegido: p20-p80)", flush=True)
        curvas["cuantiles"] = {"elegido": "p20-p80", "metodo": "partición oficial; calibración conformal en 15% de entrenamiento",
                               "puntos": curva_cuantiles(df, grupos, X_full, M, y, args.hilos)}
    out = {"fecha": pd.Timestamp.today().strftime("%Y-%m-%d"), "alcance": alcance(), "n": len(df),
           "elegidos": ELEGIDOS, "curvas": curvas}
    salida.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"escrito {salida}")


if __name__ == "__main__":
    main()
