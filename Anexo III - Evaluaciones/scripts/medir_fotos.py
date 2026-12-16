"""Cómo conviene representar las fotos para estimar el precio? Codificadores y forma de fusión.

QUÉ SE COMPARA (todo sobre el modelo, mismas variables salvo las de las fotos)
- sin fotos
- con las MISMAS fotos, hasta 12 por aviso: ResNet50 (ImageNet, 2048), CLIP multilingüe (512) y
  DINOv2 (768)
- con la galería completa: CLIP (lo que usa el sistema), DINOv2 y los dos juntos;
- fusión tardía con CLIP completo: un XGBoost chico aprende, desde las componentes de las fotos, el
  residuo del modelo sin fotos; el peso de la corrección se elige en validación (como el cuaderno 10).

    set PROPIA_ALCANCE=la_plata
    venv\\Scripts\\python.exe -m scripts.medir_fotos [--semillas 42 43 44 45] [--hilos 12]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, "src")
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

from propia.ml import ensamble  # noqa: E402
from propia.ml.champion import N_BAG, PARAMS  # noqa: E402
from propia.ml.dataset import (add_cubierta_features, add_mercado_feature, add_zonal_features,  # noqa: E402
                               alcance, assign_groups, grouped_stratified_split, load_frame, make_xy,
                               ratios_cubierta)
from scripts.medir_modelos import ape, comparar  # noqa: E402

NIVEL = ["zona_usd_m2_k15", "zona_usd_m2_k50"]
K = 16
PROC = Path("data/processed")


def promedios(df: pd.DataFrame, vectores: np.ndarray, filas_idx: np.ndarray, claves: list) -> np.ndarray:
    """Promedio por aviso de los vectores de las filas indicadas; NaN si el aviso no tiene ninguna."""
    suma, cnt = {}, {}
    for v, k in zip(vectores, claves):
        if np.isnan(v).any():
            continue
        if k in suma:
            suma[k] += v
            cnt[k] += 1
        else:
            suma[k] = v.astype(np.float64).copy()
            cnt[k] = 1
    dim = vectores.shape[1]
    keys = list(zip(df["portal"], df["id_portal"].astype(str)))
    return np.vstack([(suma[k] / cnt[k]) if k in suma else np.full(dim, np.nan) for k in keys]).astype(np.float32)


def pca_train(M: np.ndarray, tr: np.ndarray, k: int = K) -> np.ndarray:
    media = np.nan_to_num(np.nanmean(M[tr], axis=0))
    Mi = np.where(np.isnan(M), media, M)
    sc = StandardScaler().fit(Mi[tr])
    return PCA(n_components=k, random_state=0).fit(sc.transform(Mi[tr])).transform(sc.transform(Mi))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", nargs="+", type=int, default=[42, 43, 44, 45])
    ap.add_argument("--hilos", type=int, default=12)
    ap.add_argument("--salida", default=None)
    args = ap.parse_args()
    salida = args.salida or ("data/processed/fotos_la_plata.json" if alcance() == "la_plata"
                             else "data/processed/fotos.json")
    rng = np.random.default_rng(0)

    df = load_frame()
    grupos = assign_groups(df)
    X_full, y_s = make_xy(df, "full")
    y = y_s.to_numpy(float)
    print(f"alcance {alcance()} | corpus {len(df)} filas", flush=True)

    # índice del master (CLIP y DINOv2 comparten el mismo, verificado byte a byte)
    claves_master = [(r["portal"], str(r["id_portal"])) for r in
                     map(json.loads, (PROC / "foto_vectores.jsonl").open(encoding="utf-8"))]
    clip = np.load(PROC / "foto_vectores.npy", mmap_mode="r")
    dino = np.load(PROC / "foto_vectores_dino.npy", mmap_mode="r")
    muestra = json.loads((PROC / "muestra_fotos_12_la_plata.json").read_text(encoding="utf-8"))
    filas12 = np.array([m["fila"] for m in muestra])
    claves12 = [(m["portal"], m["id_portal"]) for m in muestra]
    resnet12 = np.load(PROC / "resnet_muestra_12_la_plata.npy")
    # fotos que ya no están en disco (borradas como duplicadas): se sacan
    # de los tres codificadores, para que los tres vean exactamente las mismas
    ok = ~np.isnan(resnet12).any(axis=1)
    filas12, resnet12 = filas12[ok], resnet12[ok]
    claves12 = [c for c, o in zip(claves12, ok) if o]
    en_df = {(p, str(i)) for p, i in zip(df["portal"], df["id_portal"].astype(str))}
    todas = np.array([i for i, k in enumerate(claves_master) if k in en_df])
    claves_todas = [claves_master[i] for i in todas]
    print(f"fotos: {len(filas12)} en la muestra de 12 por aviso, {len(todas)} en las galerías completas", flush=True)
    G = {
        "resnet50_12": promedios(df, resnet12, filas12, claves12),
        "clip_12": promedios(df, np.asarray(clip[filas12]), filas12, claves12),
        "dinov2_12": promedios(df, np.asarray(dino[filas12]), filas12, claves12),
        "clip_completo": promedios(df, np.asarray(clip[todas]), todas, claves_todas),
        "dinov2_completo": promedios(df, np.asarray(dino[todas]), todas, claves_todas),
    }
    print("promedios de galería listos", flush=True)

    params = {**PARAMS, "n_jobs": args.hilos}
    filas = []
    for s in args.semillas:
        es_test = grouped_stratified_split(df, seed=s)
        te = es_test.to_numpy()
        tr = ~te
        es_val = grouped_stratified_split(df[~es_test], test_size=0.15, seed=s + 1).to_numpy()
        val = np.zeros(len(df), bool)
        val[np.where(tr)[0][es_val]] = True
        fit = tr & ~val
        zonal = add_zonal_features(df, es_test, grupos)[NIVEL]
        base = add_mercado_feature(pd.concat([add_cubierta_features(X_full, df, ratios_cubierta(df, ~es_test)),
                                              zonal], axis=1))
        comps = {k: pd.DataFrame(pca_train(M, tr), columns=[f"{k}_{i}" for i in range(K)], index=df.index)
                 for k, M in G.items()}

        def correr(X):
            m = ensamble.entrenar(params, X[fit], y[fit], n=N_BAG, semilla=s, eval_set=[(X[val], y[val])])
            return m, m.predict(X[te])

        preds = {}
        m0, preds["sin_fotos"] = correr(base)
        for k in G:
            preds[k] = correr(pd.concat([base, comps[k]], axis=1))[1]
        preds["clip_y_dinov2_completo"] = correr(pd.concat([base, comps["clip_completo"], comps["dinov2_completo"]], axis=1))[1]
        # fusión tardía: residuo del modelo sin fotos explicado por las fotos (como el cuaderno 10)
        con_foto = ~np.isnan(G["clip_completo"]).any(axis=1)
        vk = comps["clip_completo"].to_numpy()
        res = y - m0.predict(base)
        fh = fit & con_foto
        rm = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=s,
                          n_jobs=args.hilos).fit(vk[fh], res[fh])
        corr = np.where(con_foto, rm.predict(vk), 0.0)
        p_val = m0.predict(base[val])
        alfa = min(np.linspace(0, 1.5, 16), key=lambda a: float(np.median(ape(p_val + a * corr[val], y[val]))))
        preds["fusion_tardia_clip"] = preds["sin_fotos"] + alfa * corr[te]

        e = {k: ape(v, y[te]) for k, v in preds.items()}
        fila = {"semilla": s, "n_test": int(te.sum()), "alfa_fusion_tardia": round(float(alfa), 2),
                "medape": {k: round(float(np.median(v)), 2) for k, v in e.items()},
                "contra_sin_fotos": {k: comparar(e["sin_fotos"], v, rng) for k, v in e.items() if k != "sin_fotos"},
                "contra_clip_completo": {k: comparar(e["clip_completo"], v, rng) for k, v in e.items()
                                         if k != "clip_completo"},
                "resnet_contra_clip_mismas_fotos": comparar(e["clip_12"], e["resnet50_12"], rng),
                "dinov2_contra_clip_mismas_fotos": comparar(e["clip_12"], e["dinov2_12"], rng)}
        filas.append(fila)
        print(f"semilla {s}: " + "  ".join(f"{k} {v:.2f}" for k, v in fila["medape"].items()), flush=True)

    nombres = list(filas[0]["medape"])
    resumen = {k: {"medape_media": round(float(np.mean([f["medape"][k] for f in filas])), 2),
                   "medape_por_semilla": [f["medape"][k] for f in filas]} for k in nombres}
    for k in nombres:
        if k != "sin_fotos":
            cc = [f["contra_sin_fotos"][k] for f in filas]
            resumen[k]["aporte_sobre_sin_fotos_pp"] = [c["delta_pp"] for c in cc]
            resumen[k]["aporte_demostrado"] = all(c["ic95"][1] < 0 for c in cc)
    for par in ("resnet_contra_clip_mismas_fotos", "dinov2_contra_clip_mismas_fotos"):
        cc = [f[par] for f in filas]
        resumen[par] = {"delta_pp_por_semilla": [c["delta_pp"] for c in cc], "ic95_por_semilla": [c["ic95"] for c in cc],
                        "wilcoxon_p_por_semilla": [c["wilcoxon_p"] for c in cc]}
    print("\n" + json.dumps(resumen, ensure_ascii=False, indent=1))
    out = {"fecha": pd.Timestamp.today().strftime("%Y-%m-%d"), "alcance": alcance(), "n": len(df), "k_pca": K,
           "semillas": args.semillas, "resumen": resumen, "filas": filas}
    Path(salida).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"escrito {salida}")


if __name__ == "__main__":
    main()
