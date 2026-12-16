"""¿Qué modelo estima mejor el precio de publicación? Comparación de cinco modelos con un mismo protocolo.

POR QUÉ
-------
Se comparan cinco modelos cada uno con su motivo:

1. Los tres del plan incial: la regresión lineal (el baseline obligatorio), XGBoost (el modelo
   principal del plan. Se usa el campeón, que promedia 5 XGBoost con distinta semilla) y la red neuronal
   MLP (nombrada en el marco teórico).
2. **PLS** (regresión por mínimos cuadrados parciales): pensada para muchas variables correlacionadas, como
   las distancias y los componentes de las fotos.
3. **Random Forest**: el otro modelo de árboles de referencia en ejemplos de precios de viviendas
   (Čeh et al., 2018). Promedia árboles independientes, mientras que el boosting los encadena.

Como referencia, sin ser un modelo, se agrega el método comparativo de un tasador: la mediana zonal del
USD/m² por la superficie.

CÓMO SE HACE
------------------
- **Mismas variables para todos**: las del campeón (estructurales + atributos del texto + geografía +
  nivel zonal + rasgo de mercado + lote/cubierta + 16 componentes de las fotos). Ningún modelo corre con
  más o menos información, lo que se compara es el modelo.
- **Mismas filas**: las 4 particiones agrupadas por duplicados (semillas 42-45), y dentro del
  entrenamiento la misma partición de validación (15%) para todos.
- **Cada modelo recibe lo que necesita**: los que no toleran faltantes o escalas distintas (lineal, PLS,
  MLP) imputan con la mediana y estandarizan entradas (y el objetivo, en la MLP), todo ajustado solo con
  entrenamiento. Los árboles reciben las columnas tal cual.
- **Cada modelo elige sus hiperparámetros en validación** (una grilla chica por modelo, nunca mirando
  la prueba).
- **Prueba emparejada por aviso** contra el campeón: Wilcoxon de rangos con signo a dos colas y
  bootstrap (B = 2.000) del cambio en la MedAPE, igual que la hipótesis.

Se reportan la MedAPE (la métrica de cabecera), el error mediano en dólares, el R² en dólares, el error
por tipo y en el quintil caro, y el tiempo de entrenamiento.

    set PROPIA_ALCANCE=la_plata
    venv\\Scripts\\python.exe -m scripts.medir_modelos [--semillas 42 43 44 45] [--hilos 8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

from propia.ml import ensamble  # noqa: E402
from propia.ml.champion import N_BAG, PARAMS  # noqa: E402
from propia.ml.cotizador.features import PCA_K, gallery_means, vis_matrix, vis_pca  # noqa: E402
from propia.ml.dataset import (add_cubierta_features, add_mercado_feature, add_zonal_features,  # noqa: E402
                               alcance, assign_groups, grouped_stratified_split, load_frame, make_xy,
                               ratios_cubierta)

NIVEL = ["zona_usd_m2_k15", "zona_usd_m2_k50"]
B = 2000

# grupo: "plan" = nombrado en el plan de mayo; "nuevo" = sumado después; "referencia" = sin modelo
FAMILIAS = [
    ("mercado", "referencia", "Mediana zonal del USD/m² × superficie (método comparativo de un tasador)"),
    ("lineal", "plan", "Regresión lineal (mínimos cuadrados), baseline obligatorio del plan"),
    ("mlp", "plan", "Red neuronal MLP"),
    ("pls", "nuevo", "Regresión por mínimos cuadrados parciales (PLS)"),
    ("random_forest", "nuevo", "Random Forest"),
    ("campeon", "plan", "XGBoost: el campeón, promedio de 5 XGBoost con distinta semilla"),
]

GRILLAS = {
    "pls": [{"n_components": k} for k in (2, 5, 10, 15, 20, 30, 45, 60)],
    "random_forest": [{"max_features": f, "min_samples_leaf": m} for f in (0.33, 0.5, 1.0) for m in (1, 3)],
    "mlp": [{"hidden_layer_sizes": h, "alpha": a} for h, a in
            (((64,), 1e-3), ((128,), 1e-3), ((128, 64), 1e-3), ((128, 64), 1e-2), ((256, 128), 1e-2),
             ((256, 128, 64), 1e-2))],
}
MLP_FIJOS = dict(activation="relu", solver="adam", learning_rate_init=1e-3, batch_size=256, max_iter=600,
                 early_stopping=True, n_iter_no_change=25, validation_fraction=0.15)


def ape(pred_log, true_log) -> np.ndarray:
    p, t = 10 ** np.asarray(pred_log, float), 10 ** np.asarray(true_log, float)
    return np.abs(p - t) / t * 100


def medape(pred_log, true_log) -> float:
    return float(np.median(ape(pred_log, true_log)))


def metricas(df_te: pd.DataFrame, pred_log, true_log) -> dict:
    p, t = 10 ** np.asarray(pred_log, float), 10 ** np.asarray(true_log, float)
    e = np.abs(p - t) / t * 100
    out = {"medape": round(float(np.median(e)), 2), "medae_usd": round(float(np.median(np.abs(p - t)))),
           "r2_usd": round(float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)), 3),
           # el R² en dólares lo hunde un solo aviso extremo mal predicho (le pasa a los lineales); el de
           # log10 es la escala en la que se entrena
           "r2_log10": round(float(1 - np.sum((np.asarray(pred_log) - true_log) ** 2)
                                   / np.sum((true_log - np.mean(true_log)) ** 2)), 3),
           "pct_dentro_10": round(float((e <= 10).mean() * 100), 1),
           "pct_dentro_20": round(float((e <= 20).mean() * 100), 1)}
    for tipo in ("Casa", "Departamento", "PH"):
        m = (df_te["tipo"] == tipo).to_numpy()
        if m.sum() >= 20:
            out[tipo] = round(float(np.median(e[m])), 2)
    out["quintil_caro"] = round(float(np.median(e[t >= np.quantile(t, 0.8)])), 2)
    return out


def comparar(campeon: np.ndarray, otro: np.ndarray, rng: np.random.Generator) -> dict:
    """Errores por aviso del campeón y de otro modelo sobre los mismos avisos de prueba."""
    d = otro - campeon
    w = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
    idx = rng.integers(0, len(d), size=(B, len(d)))
    deltas = np.median(otro[idx], axis=1) - np.median(campeon[idx], axis=1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta_pp": round(float(np.median(otro) - np.median(campeon)), 2),
            "ic95": [round(float(lo), 2), round(float(hi), 2)], "wilcoxon_p": float(w.pvalue),
            "avisos_donde_el_otro_acierta_mejor": int((d < 0).sum()),
            "avisos_donde_el_campeon_acierta_mejor": int((d > 0).sum())}


class Escalado:
    """Imputación por mediana + estandarización, ajustadas solo con las filas de ajuste."""

    def __init__(self, Xfit: np.ndarray):
        self.imp = SimpleImputer(strategy="median").fit(Xfit)
        self.esc = StandardScaler().fit(self.imp.transform(Xfit))

    def __call__(self, Z: np.ndarray) -> np.ndarray:
        return self.esc.transform(self.imp.transform(Z))


def elegir(nombre: str, crear, Xf, yf, Xv, yv, desescalar=lambda z: z, fit_kw=None) -> tuple:
    """Prueba la grilla de la familia y se queda con la mejor en validación."""
    mejor = None
    for cfg in GRILLAS[nombre]:
        m = crear(cfg)
        m.fit(Xf, yf, **(fit_kw(Xv) if fit_kw else {}))
        mv = medape(desescalar(np.ravel(m.predict(Xv))), yv)
        if mejor is None or mv < mejor[0]:
            mejor = (mv, cfg, m)
    return mejor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", nargs="+", type=int, default=[42, 43, 44, 45])
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--solo", nargs="*", default=None, help="correr solo estas familias (el campeón va siempre)")
    args = ap.parse_args()
    salida = args.salida or ("data/processed/modelos_la_plata.json" if alcance() == "la_plata"
                             else "data/processed/modelos.json")
    rng = np.random.default_rng(0)
    familias = [f for f in FAMILIAS if args.solo is None or f[0] in args.solo or f[0] == "campeon"]

    df = load_frame()
    grupos = assign_groups(df)
    X_full, y = make_xy(df, "full")
    area = pd.to_numeric(df["area_total"], errors="coerce").to_numpy(float)
    print(f"alcance {alcance()} | corpus {len(df)} filas | semillas {args.semillas} | "
          f"familias {[f[0] for f in familias]}", flush=True)
    M = vis_matrix(df, gallery_means())
    yv_all = y.to_numpy(float)

    filas = []
    for s in args.semillas:
        es_test = grouped_stratified_split(df, seed=s)
        te = es_test.to_numpy()
        es_val = grouped_stratified_split(df[~es_test], test_size=0.15, seed=s + 1).to_numpy()
        val = np.zeros(len(df), bool)
        val[np.where(~te)[0][es_val]] = True
        fit = ~te & ~val

        zonal = add_zonal_features(df, es_test, grupos)[NIVEL]
        vpca, _, _, _ = vis_pca(M, (~es_test).to_numpy())
        vis = pd.DataFrame(vpca, columns=[f"vis_{i}" for i in range(PCA_K)], index=df.index)
        X_s = add_cubierta_features(X_full, df, ratios_cubierta(df, ~es_test))
        X = pd.concat([add_mercado_feature(pd.concat([X_s, zonal], axis=1)), vis], axis=1).astype(float)
        Xa = X.to_numpy(float)
        df_te, y_te = df[es_test], yv_all[te]
        yf, yval = yv_all[fit], yv_all[val]
        esc = Escalado(Xa[fit])
        Zf, Zv, Zt = esc(Xa[fit]), esc(Xa[val]), esc(Xa[te])
        esc_y = StandardScaler().fit(yf.reshape(-1, 1))
        yf_z = esc_y.transform(yf.reshape(-1, 1)).ravel()
        des_y = lambda z: esc_y.inverse_transform(np.asarray(z).reshape(-1, 1)).ravel()  # noqa: E731

        preds, info = {}, {}
        for nombre, _, _ in familias:
            t0 = time.time()
            cfg, mval = None, None
            if nombre == "mercado":
                preds[nombre] = np.log10(zonal["zona_usd_m2_k50"].to_numpy(float) * area)[te]
            elif nombre == "lineal":
                m = LinearRegression().fit(Zf, yf)
                preds[nombre] = m.predict(Zt)
            elif nombre == "pls":
                mval, cfg, m = elegir(nombre, lambda c: PLSRegression(**c, scale=False), Zf, yf, Zv, yval)
                preds[nombre] = np.ravel(m.predict(Zt))
            elif nombre == "mlp":
                mval, cfg, m = elegir(nombre, lambda c: MLPRegressor(**MLP_FIJOS, **c, random_state=s),
                                      Zf, yf_z, Zv, yval, desescalar=des_y)
                preds[nombre] = des_y(m.predict(Zt))
            elif nombre == "random_forest":
                mval, cfg, m = elegir(nombre, lambda c: RandomForestRegressor(
                    n_estimators=500, **c, n_jobs=args.hilos, random_state=s), Xa[fit], yf, Xa[val], yval)
                preds[nombre] = m.predict(Xa[te])
            elif nombre == "campeon":
                m = ensamble.entrenar({**PARAMS, "n_jobs": args.hilos}, X[fit], yf, n=N_BAG, semilla=s,
                                      eval_set=[(X[val], yval)])
                preds[nombre] = m.predict(X[te])
                cfg = {"max_depth": PARAMS["max_depth"], "arboles_promediados": N_BAG}
            seg = round(time.time() - t0, 1)
            info[nombre] = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in (cfg or {}).items()},
                            "medape_validacion": round(mval, 2) if mval is not None else None, "segundos": seg}
            print(f"  semilla {s} · {nombre:14} {medape(preds[nombre], y_te):6.2f}%  ({seg:.0f} s) {cfg or ''}",
                  flush=True)

        errores = {k: ape(v, y_te) for k, v in preds.items()}
        fila = {"semilla": s, "n_test": int(te.sum()), "modelos": {}}
        for nombre, _, _ in familias:
            fila["modelos"][nombre] = {**metricas(df_te, preds[nombre], y_te), **info[nombre]}
            if nombre != "campeon":
                fila["modelos"][nombre]["contra_campeon"] = comparar(errores["campeon"], errores[nombre], rng)
        filas.append(fila)
        Path(salida).write_text(json.dumps({"parcial": True, "filas": filas}, ensure_ascii=False, indent=1),
                                encoding="utf-8")

    resumen = []
    for nombre, grupo, desc in familias:
        v = [f["modelos"][nombre]["medape"] for f in filas]
        r = {"modelo": nombre, "grupo": grupo, "descripcion": desc, "medape_media": round(float(np.mean(v)), 2),
             "medape_desvio": round(float(np.std(v, ddof=1)), 2) if len(v) > 1 else 0.0, "medape_por_semilla": v,
             "segundos_medios": round(float(np.mean([f["modelos"][nombre]["segundos"] for f in filas])), 1)}
        for k in ("medae_usd", "r2_usd", "r2_log10", "pct_dentro_10", "pct_dentro_20", "Casa", "Departamento", "PH", "quintil_caro"):
            vals = [f["modelos"][nombre].get(k) for f in filas]
            if all(x is not None for x in vals):
                r[k] = round(float(np.mean(vals)), 3 if k.startswith("r2") else 2)
        if nombre != "campeon":
            cc = [f["modelos"][nombre]["contra_campeon"] for f in filas]
            r["contra_campeon"] = {"delta_pp_por_semilla": [c["delta_pp"] for c in cc],
                                   "ic95_por_semilla": [c["ic95"] for c in cc],
                                   "wilcoxon_p_por_semilla": [c["wilcoxon_p"] for c in cc],
                                   "peor_que_el_campeon_en_todas": all(c["ic95"][0] > 0 for c in cc),
                                   "mejor_que_el_campeon_en_todas": all(c["ic95"][1] < 0 for c in cc)}
        resumen.append(r)
    resumen.sort(key=lambda r: r["medape_media"])
    print("\n" + "=" * 90)
    print(f"{'modelo':16}{'grupo':7}{'MedAPE':>9}{'±':>6}{'USD med':>10}{'R² log':>7}{'Casa':>7}{'Depto':>7}{'seg':>7}  vs campeón")
    for r in resumen:
        cc = r.get("contra_campeon")
        txt = "—" if cc is None else ("peor en las 4" if cc["peor_que_el_campeon_en_todas"] else
                                     "mejor en las 4" if cc["mejor_que_el_campeon_en_todas"] else "no distinguible")
        print(f"{r['modelo']:16}{r['grupo']:7}{r['medape_media']:9.2f}{r['medape_desvio']:6.2f}"
              f"{r.get('medae_usd', 0):10.0f}{r.get('r2_log10', 0):7.3f}{r.get('Casa', 0):7.2f}"
              f"{r.get('Departamento', 0):7.2f}{r['segundos_medios']:7.0f}  {txt}")
    out = {"fecha": pd.Timestamp.today().strftime("%Y-%m-%d"), "alcance": alcance(), "n": len(df),
           "semillas": args.semillas, "bootstrap_B": B, "grillas": {k: [{a: (list(b) if isinstance(b, tuple) else b)
                                                                       for a, b in c.items()} for c in v]
                                                                   for k, v in GRILLAS.items()},
           "campeon_params": {k: v for k, v in PARAMS.items() if k != "n_jobs"}, "n_bag": N_BAG,
           "resumen": resumen, "filas": filas}
    Path(salida).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nescrito {salida}")


if __name__ == "__main__":
    main()
