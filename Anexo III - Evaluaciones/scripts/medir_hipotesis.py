"""Prueba estadística de la hipótesis + análisis de residuos del cotizador.

La comparación se hace EMPAREJADA POR AVISO: para cada propiedad del conjunto de
prueba se mide el error con y sin fotos (mismo split, misma validación, mismo random_state) y se
pregunta si la diferencia por aviso es cero.

  H0: el error porcentual absoluto por aviso es el mismo con y sin la capa nueva.
  H1: la capa nueva lo cambia.
  Prueba: Wilcoxon de rangos con signo sobre los pares, por semilla; más un bootstrap
  del cambio en la MedAPE (2.000 re-muestreos del conjunto de prueba) con su intervalo del 95%.

Lo mismo para la geografía (tabular -> +geo) y el nivel zonal (+geo -> +zonal).

    venv\\Scripts\\python.exe -m scripts.medir_hipotesis [--semillas 42 43 44 45] [--hilos 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

from propia.ml import ensamble  # noqa: E402
from propia.ml.champion import N_BAG, PARAMS  # noqa: E402
from propia.ml.cotizador.features import PCA_K, gallery_means, vis_matrix, vis_pca  # noqa: E402
from propia.ml.dataset import (add_cubierta_features, add_mercado_feature, add_zonal_features, assign_groups,  # noqa: E402
                               grouped_stratified_split, load_frame, make_xy, ratios_cubierta)

NIVEL = ["zona_usd_m2_k15", "zona_usd_m2_k50"]
ESCALONES = ["mercado", "lineal", "tabular", "full", "full+zonal", "full+zonal+visual"]
COMPARACIONES = [("geografia", "tabular", "full"), ("nivel zonal", "full", "full+zonal"),
                 ("fotos", "full+zonal", "full+zonal+visual")]
B = 2000  # re-muestreos del bootstrap


def ape(pred_log, true_log) -> np.ndarray:
    p, t = 10 ** np.asarray(pred_log, float), 10 ** np.asarray(true_log, float)
    return np.abs(p - t) / t * 100


def bootstrap_delta_medape(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    """Cambio en la MedAPE (b - a) re-muestreando los MISMOS avisos para los dos modelos."""
    n = len(a)
    idx = rng.integers(0, n, size=(B, n))
    deltas = np.median(b[idx], axis=1) - np.median(a[idx], axis=1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta_pp": round(float(np.median(b) - np.median(a)), 2),
            "ic95": [round(float(lo), 2), round(float(hi), 2)],
            "p_cruza_cero": bool(lo <= 0 <= hi)}


def comparar(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    """a = errores con el modelo chico, b = con el modelo grande; pares por aviso."""
    d = b - a
    w = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
    mejora = int((d < 0).sum()); empeora = int((d > 0).sum())
    signo = stats.binomtest(mejora, mejora + empeora, 0.5, alternative="two-sided")
    return {"n": int(len(d)), "wilcoxon_p": float(w.pvalue), "avisos_que_mejoran": mejora,
            "avisos_que_empeoran": empeora, "signo_p": float(signo.pvalue),
            "mediana_dif_ape_pp": round(float(np.median(d)), 3),
            "bootstrap": bootstrap_delta_medape(a, b, rng)}


def residuos(df_te: pd.DataFrame, pred_log: np.ndarray, true_log: np.ndarray) -> dict:
    """Lo que la MedAPE no muestra: hacia dónde se equivoca y cuánto, en USD."""
    p, t = 10 ** np.asarray(pred_log, float), 10 ** np.asarray(true_log, float)
    err_pct = (p - t) / t * 100            # con signo: negativo = subestima
    out: dict = {}
    out["mae_usd"] = round(float(np.mean(np.abs(p - t))))
    out["medae_usd"] = round(float(np.median(np.abs(p - t))))
    out["r2_log10"] = round(float(1 - np.sum((pred_log - true_log) ** 2) / np.sum((true_log - true_log.mean()) ** 2)), 3)
    out["r2_usd"] = round(float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)), 3)
    out["error_con_signo_mediano_pct"] = round(float(np.median(err_pct)), 2)
    out["pct_subestima"] = round(float((p < t).mean() * 100), 1)
    q = pd.Series(pd.qcut(t, 5, labels=["q1 más baratas", "q2", "q3", "q4", "q5 más caras"]))
    out["por_quintil_de_precio"] = {}
    for k in q.cat.categories:
        m = (q == k).to_numpy()
        out["por_quintil_de_precio"][str(k)] = {
            "n": int(m.sum()), "precio_mediano": round(float(np.median(t[m]))),
            "error_con_signo_mediano_pct": round(float(np.median(err_pct[m])), 2),
            "medape": round(float(np.median(np.abs(err_pct[m]))), 2),
            "pct_subestima": round(float((p[m] < t[m]).mean() * 100), 1)}
    for col, nombre in (("tipo", "por_tipo"), ("ciudad_norm", "por_ciudad")):
        out[nombre] = {}
        for v in df_te[col].dropna().unique():
            m = (df_te[col] == v).to_numpy()
            if m.sum() >= 20:
                out[nombre][str(v)] = {"n": int(m.sum()),
                                       "error_con_signo_mediano_pct": round(float(np.median(err_pct[m])), 2),
                                       "medape": round(float(np.median(np.abs(err_pct[m]))), 2)}
    peores = np.argsort(-np.abs(err_pct))[:20]
    out["peores_20"] = [
        {"portal": df_te.iloc[i]["portal"], "id_portal": str(df_te.iloc[i]["id_portal"]),
         "tipo": df_te.iloc[i]["tipo"], "ciudad": df_te.iloc[i]["ciudad_norm"],
         "area_total": float(df_te.iloc[i]["area_total"]) if pd.notna(df_te.iloc[i]["area_total"]) else None,
         "publicado": round(float(t[i])), "estimado": round(float(p[i])), "error_pct": round(float(err_pct[i]), 1),
         "url": df_te.iloc[i].get("url")}
        for i in peores]
    return out


def gemelos_en_portal(df: pd.DataFrame, grupos: pd.Series) -> pd.Series:
    """Clave de 'gemelo dentro del portal': mismo portal, precio, superficie y coordenada.

    El dedup entre portales no los agrupa (está pensado para parear ENTRE portales), así que
    pueden quedar uno en entrenamiento y otro en prueba. Devuelve la clave solo para las filas
    que tienen al menos un gemelo y que NO comparten ya grupo de dedup con él.
    """
    key = (df["portal"].astype(str) + "|" + df["precio"].round(0).astype(str) + "|"
           + df["area_total"].round(0).astype(str) + "|" + df["lat"].round(5).astype(str) + "|"
           + df["lon"].round(5).astype(str))
    tam = key.map(key.value_counts())
    key = key.where(tam > 1)
    # si todos los miembros de la clave ya caen en el mismo grupo de dedup, el split ya los cuida
    g_por_key = pd.DataFrame({"k": key, "g": grupos}).dropna().groupby("k")["g"].nunique()
    ya_cuidados = set(g_por_key[g_por_key == 1].index)
    return key.where(~key.isin(ya_cuidados))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", nargs="+", type=int, default=[42, 43, 44, 45])
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--salida", default="data/processed/hipotesis.json")
    ap.add_argument("--solo-ciudad", default=None,
                    help="entrena con todo el corpus pero compara solo los avisos de prueba de esa ciudad "
                         "(control de que la conclusion no depende de Berisso y Ensenada, 2026-10-28)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    df = load_frame()
    grupos = assign_groups(df)
    X_tab, y = make_xy(df, "tabular")
    X_full, _ = make_xy(df, "full")
    area = pd.to_numeric(df["area_total"], errors="coerce").to_numpy(float)
    gem = gemelos_en_portal(df, grupos)
    print(f"corpus de modelado: {len(df)} filas | semillas {args.semillas}", flush=True)
    print(f"gemelos dentro del portal no cubiertos por el dedup: {gem.notna().sum()} filas en "
          f"{gem.nunique()} claves", flush=True)

    print("cargando promedios de galeria del master CLIP...", flush=True)
    M = vis_matrix(df, gallery_means())
    xgb_params = {**PARAMS, "n_jobs": args.hilos}

    por_semilla = []
    oficial = None
    for s in args.semillas:
        es_test = grouped_stratified_split(df, seed=s)
        df_tr = df[~es_test]
        es_val = grouped_stratified_split(df_tr, test_size=0.15, seed=s + 1)
        fit = ~es_val.values
        te = es_test.to_numpy()
        y_te = y[es_test].values
        df_te = df[es_test]

        zonal = add_zonal_features(df, es_test, grupos)[NIVEL]
        ratios = ratios_cubierta(df, ~es_test)
        X_tab_s = add_cubierta_features(X_tab, df, ratios)
        X_full_s = add_cubierta_features(X_full, df, ratios)
        vpca, _, _, _ = vis_pca(M, (~es_test).to_numpy())
        vis = pd.DataFrame(vpca, columns=[f"vis_{i}" for i in range(PCA_K)], index=df.index)

        errores: dict[str, np.ndarray] = {}
        preds: dict[str, np.ndarray] = {}
        preds["mercado"] = np.log10(zonal["zona_usd_m2_k50"].to_numpy(float) * area)[te]
        lin = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
        Xf = X_full.to_numpy(float)
        lin.fit(Xf[~te], y[~es_test].values)
        preds["lineal"] = lin.predict(Xf[te])
        # mismo estimador que el campeon desde el 2026-10-27 (promedio de N_BAG arboles) y el rasgo de
        # mercado en los escalones con nivel zonal
        con_zonal = add_mercado_feature(pd.concat([X_full_s, zonal], axis=1))
        variantes = {"tabular": X_tab_s, "full": X_full_s,
                     "full+zonal": con_zonal,
                     "full+zonal+visual": pd.concat([con_zonal, vis], axis=1)}
        for nombre, X in variantes.items():
            Xtr, ytr = X[~es_test], y[~es_test]
            m = ensamble.entrenar(xgb_params, Xtr[fit], ytr[fit], n=N_BAG, semilla=s,
                                  eval_set=[(Xtr[es_val.values], ytr[es_val.values])])
            preds[nombre] = m.predict(X[es_test])
        for k, pr in preds.items():
            errores[k] = ape(pr, y_te)
        # el modelo es el mismo; solo cambia sobre que avisos de prueba se compara
        sel = (df_te["ciudad_norm"] == args.solo_ciudad).to_numpy() if args.solo_ciudad else np.ones(len(df_te), bool)
        errores = {k: v[sel] for k, v in errores.items()}
        preds = {k: v[sel] for k, v in preds.items()}
        y_te, df_te = y_te[sel], df_te[sel]

        fila = {"semilla": s, "n_test": int(sel.sum()),
                "medape": {k: round(float(np.median(v)), 2) for k, v in errores.items()},
                "comparaciones": {}}
        for nombre, chico, grande in COMPARACIONES:
            fila["comparaciones"][nombre] = comparar(errores[chico], errores[grande], rng)

        # gemelos dentro del portal partidos entre entrenamiento y prueba
        g_te, g_tr = gem[es_test][sel], gem[~es_test]
        partidos = set(g_te.dropna()) & set(g_tr.dropna())
        con_gemelo_en_train = g_te.isin(partidos).to_numpy()
        e = errores["full+zonal+visual"]
        fila["gemelos_en_portal"] = {
            "claves_partidas": len(partidos), "filas_de_prueba_con_gemelo_en_entrenamiento": int(con_gemelo_en_train.sum()),
            "medape_esas_filas": round(float(np.median(e[con_gemelo_en_train])), 2) if con_gemelo_en_train.any() else None,
            "medape_completo": round(float(np.median(e)), 2),
            "medape_sin_esas_filas": round(float(np.median(e[~con_gemelo_en_train])), 2)}
        por_semilla.append(fila)
        c = fila["comparaciones"]
        print(f"semilla {s} (test {sel.sum()}): " + "  ".join(f"{k} {fila['medape'][k]:.2f}" for k in ESCALONES), flush=True)
        for nombre, _, _ in COMPARACIONES:
            r = c[nombre]
            print(f"   {nombre:12} Δ {r['bootstrap']['delta_pp']:+.2f} pp  IC95 {r['bootstrap']['ic95']}  "
                  f"Wilcoxon p={r['wilcoxon_p']:.2g}  mejoran {r['avisos_que_mejoran']} / empeoran {r['avisos_que_empeoran']}", flush=True)
        gp = fila["gemelos_en_portal"]
        print(f"   gemelos partidos: {gp['claves_partidas']} claves, {gp['filas_de_prueba_con_gemelo_en_entrenamiento']} filas de prueba; "
              f"MedAPE {gp['medape_completo']} -> {gp['medape_sin_esas_filas']} sin ellas", flush=True)
        if s == 42:
            oficial = {"residuos_modelo_completo": residuos(df_te, preds["full+zonal+visual"], y_te),
                       "residuos_lineal": {k: v for k, v in residuos(df_te, preds["lineal"], y_te).items() if k != "peores_20"}}

    resumen = {}
    for nombre, _, _ in COMPARACIONES:
        ps = [f["comparaciones"][nombre]["wilcoxon_p"] for f in por_semilla]
        ds = [f["comparaciones"][nombre]["bootstrap"]["delta_pp"] for f in por_semilla]
        ics = [f["comparaciones"][nombre]["bootstrap"]["ic95"] for f in por_semilla]
        resumen[nombre] = {"wilcoxon_p_por_semilla": ps, "wilcoxon_p_max": max(ps),
                           "delta_pp_por_semilla": ds, "ic95_por_semilla": ics,
                           "significativa_en_todas": all(p < 0.05 for p in ps) and all(hi < 0 for _, hi in ics)}
    salida = {"fecha": pd.Timestamp.today().strftime("%Y-%m-%d"), "n": len(df), "semillas": args.semillas,
              "solo_ciudad": args.solo_ciudad,
              "hiperparametros": {k: v for k, v in PARAMS.items() if k != "n_jobs"}, "bootstrap_B": B,
              "hipotesis": {"H0": "el error porcentual absoluto por aviso es el mismo con y sin la capa",
                            "prueba": "Wilcoxon de rangos con signo, dos colas, pares por aviso; bootstrap del cambio en la MedAPE"},
              "resumen": resumen, "por_semilla": por_semilla, "split_oficial": oficial}
    Path(args.salida).write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n" + json.dumps(resumen, ensure_ascii=False, indent=1))
    print(f"\nescrito {args.salida}")


if __name__ == "__main__":
    main()
