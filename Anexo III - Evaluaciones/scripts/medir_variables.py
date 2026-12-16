"""¿Por qué estas variables? Ablación por grupo e importancia por permutación sobre el modelo ganador.

POR QUÉ
-------
La cátedra preguntó por qué el modelo usa las variables que usa. La escalera (mercado → lineal →
tabular → +geo → +zonal → +fotos) responde por capas grandes; acá se responde **grupo por grupo**, con
dos mediciones que miran cosas distintas:

1. **Ablación (sacar un grupo y re-entrenar).** Para cada grupo de variables se entrena el mismo modelo
   sin ese grupo y se compara aviso por aviso contra el modelo completo (Wilcoxon de dos colas +
   bootstrap del cambio en la MedAPE, las 4 particiones). Mide lo que el grupo aporta **que no aporten
   los demás**: si dos grupos dicen lo mismo (la superficie y el rasgo de mercado, la latitud y la
   distancia al centro), sacar uno solo cuesta poco porque el otro lo cubre.
2. **Importancia por permutación (Breiman 2001; Fisher, Rudin y Dominici 2019).** Sobre el modelo ya
   entrenado, se desordenan al azar las columnas de un grupo en el conjunto de prueba y se mide cuánto
   sube el error. Mide **cuánto usa el modelo** ese grupo. Se permuta el grupo entero (no columna por
   columna) porque las columnas de un mismo grupo están correlacionadas y por separado se taparían
   entre sí.

Un grupo se justifica si la ablación muestra que quitarlo empeora (o, si es neutro, si no daña y la
literatura hedónica lo pide). Los grupos y su origen están documentados en `docs/variables.md`.

    set PROPIA_ALCANCE=la_plata
    venv\\Scripts\\python.exe -m scripts.medir_variables [--semillas 42 43 44 45] [--hilos 12]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

from propia.ml import ensamble  # noqa: E402
from propia.ml.champion import N_BAG, PARAMS  # noqa: E402
from propia.ml.cotizador.features import PCA_K, gallery_means, vis_matrix, vis_pca  # noqa: E402
from propia.ml.dataset import (ATRIBUTOS_TEXTO, add_cubierta_features, add_mercado_feature,  # noqa: E402
                               add_zonal_features, alcance, assign_groups, grouped_stratified_split,
                               load_frame, make_xy, ratios_cubierta)
from scripts.medir_modelos import ape, comparar  # noqa: E402

NIVEL = ["zona_usd_m2_k15", "zona_usd_m2_k50"]
REPETICIONES_PERMUTACION = 5


def grupos_de_columnas(cols: list[str]) -> dict[str, list[str]]:
    g = {
        "superficie": ["area_total", "area_cubierta", "descubierta", "cubierta_faltante"],
        "dormitorios y baños": ["habitaciones", "banos"],
        "antigüedad": ["antiguedad"],
        "cochera y pileta": ["cochera", "pileta"],
        "atributos de la descripción": [f"attr_{a}" for a in ATRIBUTOS_TEXTO],
        "tipo de propiedad": [c for c in cols if c.startswith("tipo_")],
        "coordenadas": ["lat", "lon"],
        "distancia al centro": ["dist_centro"],
        "servicios cercanos": [c for c in cols if (c.startswith("dist_") and c != "dist_centro") or c.startswith("n_")],
        "nivel zonal (USD/m² de los vecinos)": NIVEL,
        "rasgo de mercado": ["log10_mercado"],
        "fotos": [f"vis_{i}" for i in range(PCA_K)],
    }
    return {k: [c for c in v if c in cols] for k, v in g.items() if any(c in cols for c in v)}


def bloques_de_columnas(cols: list[str]) -> dict[str, list[str]]:
    """Bloques grandes: sacar las piezas de a una no muestra su aporte cuando se tapan entre sí."""
    g = grupos_de_columnas(cols)
    ubic = ["coordenadas", "distancia al centro", "servicios cercanos", "nivel zonal (USD/m² de los vecinos)",
            "rasgo de mercado"]
    estr = ["superficie", "dormitorios y baños", "antigüedad", "cochera y pileta", "tipo de propiedad"]
    return {
        "toda la ubicación (coordenadas, distancias, servicios, nivel zonal, mercado)": sum((g[k] for k in ubic if k in g), []),
        "ubicación del entorno (coordenadas, distancias, servicios)": sum((g[k] for k in ubic[:3] if k in g), []),
        "precio de la zona (nivel zonal y rasgo de mercado)": sum((g[k] for k in ubic[3:] if k in g), []),
        "estructura salvo la superficie (dormitorios, baños, antigüedad, cochera, pileta, tipo)":
            sum((g[k] for k in estr[1:] if k in g), []),
        "texto (atributos de la descripción)": g.get("atributos de la descripción", []),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", nargs="+", type=int, default=[42, 43, 44, 45])
    ap.add_argument("--hilos", type=int, default=12)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--bloques", action="store_true", help="sacar bloques grandes en vez de grupos chicos")
    args = ap.parse_args()
    base = "variables_bloques" if args.bloques else "variables"
    salida = args.salida or (f"data/processed/{base}_la_plata.json" if alcance() == "la_plata"
                             else f"data/processed/{base}.json")
    rng = np.random.default_rng(0)

    df = load_frame()
    grupos = assign_groups(df)
    X_full, y = make_xy(df, "full")
    M = vis_matrix(df, gallery_means())
    yv = y.to_numpy(float)
    params = {**PARAMS, "n_jobs": args.hilos}
    print(f"alcance {alcance()} | corpus {len(df)} filas | semillas {args.semillas}", flush=True)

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
        X = pd.concat([add_mercado_feature(pd.concat([X_s, zonal], axis=1)), vis], axis=1)
        # en La Plata la ciudad es constante: la dummy no aporta nada y se saca de entrada
        X = X[[c for c in X.columns if not (c.startswith("ciudad_") and X[c].nunique() <= 1)]]
        G = (bloques_de_columnas if args.bloques else grupos_de_columnas)(list(X.columns))

        def entrenar(cols):
            return ensamble.entrenar(params, X.loc[fit, cols], yv[fit], n=N_BAG, semilla=s,
                                     eval_set=[(X.loc[val, cols], yv[val])])

        completo = entrenar(list(X.columns))
        e_completo = ape(completo.predict(X[te]), yv[te])
        fila = {"semilla": s, "n_test": int(te.sum()), "medape_completo": round(float(np.median(e_completo)), 2),
                "ablacion": {}, "permutacion": {}}
        print(f"semilla {s}: completo {fila['medape_completo']:.2f}%  ({X.shape[1]} columnas)", flush=True)

        # permutación del grupo entero en la prueba, sobre el modelo completo
        Xte = X[te].reset_index(drop=True)
        for nombre, cols in G.items():
            subas = []
            for _ in range(REPETICIONES_PERMUTACION):
                Xp = Xte.copy()
                perm = rng.permutation(len(Xp))
                Xp[cols] = Xp[cols].to_numpy()[perm]
                subas.append(float(np.median(ape(completo.predict(Xp), yv[te]))) - fila["medape_completo"])
            fila["permutacion"][nombre] = {"suba_pp": round(float(np.mean(subas)), 2),
                                          "desvio": round(float(np.std(subas)), 2)}

        # ablación: re-entrenar sin el grupo
        for nombre, cols in G.items():
            resto = [c for c in X.columns if c not in cols]
            e_sin = ape(entrenar(resto).predict(X.loc[te, resto]), yv[te])
            # comparar(campeón, otro): delta = sin el grupo − completo (positivo = el grupo ayuda)
            r = comparar(e_completo, e_sin, rng)
            fila["ablacion"][nombre] = {**r, "columnas": cols}
            print(f"   sin {nombre:38} {np.median(e_sin):6.2f}%  Δ {r['delta_pp']:+.2f} pp  IC95 {r['ic95']}  "
                  f"p={r['wilcoxon_p']:.2g}  | permutar: +{fila['permutacion'][nombre]['suba_pp']:.2f} pp", flush=True)
        filas.append(fila)
        Path(salida).write_text(json.dumps({"parcial": True, "filas": filas}, ensure_ascii=False, indent=1),
                                encoding="utf-8")

    resumen = {}
    for nombre in filas[0]["ablacion"]:
        ab = [f["ablacion"][nombre] for f in filas]
        pe = [f["permutacion"][nombre]["suba_pp"] for f in filas]
        resumen[nombre] = {
            "columnas": ab[0]["columnas"],
            "ablacion_delta_pp_por_semilla": [a["delta_pp"] for a in ab],
            "ablacion_delta_pp_media": round(float(np.mean([a["delta_pp"] for a in ab])), 2),
            "ablacion_ic95_por_semilla": [a["ic95"] for a in ab],
            "ablacion_wilcoxon_p_por_semilla": [a["wilcoxon_p"] for a in ab],
            "aporte_demostrado": all(a["ic95"][0] > 0 for a in ab),
            "sacarlo_mejora": all(a["ic95"][1] < 0 for a in ab),
            "permutacion_suba_pp_media": round(float(np.mean(pe)), 2),
        }
    print("\n" + "=" * 90)
    for nombre, r in sorted(resumen.items(), key=lambda kv: -kv[1]["permutacion_suba_pp_media"]):
        lect = ("aporta (IC sin el 0 en las 4)" if r["aporte_demostrado"] else
                "sacarlo MEJORA" if r["sacarlo_mejora"] else "sin aporte propio demostrable")
        print(f"{nombre:40} permutar +{r['permutacion_suba_pp_media']:5.2f} pp | sacar Δ "
              f"{r['ablacion_delta_pp_media']:+.2f} pp {r['ablacion_delta_pp_por_semilla']}  → {lect}")
    out = {"fecha": pd.Timestamp.today().strftime("%Y-%m-%d"), "alcance": alcance(), "n": len(df),
           "semillas": args.semillas, "repeticiones_permutacion": REPETICIONES_PERMUTACION,
           "resumen": resumen, "filas": filas}
    Path(salida).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nescrito {salida}")


if __name__ == "__main__":
    main()
