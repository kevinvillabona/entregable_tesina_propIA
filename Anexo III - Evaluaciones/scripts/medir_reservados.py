"""¿La brecha predice lo que el mercado acepta? Reservados vs. avisos que siguen en venta.

La tesis declara una limitación de origen: el target es el **precio de publicación**, no el de cierre, y
no hay forma de validarlo contra transacciones. BNA +Hogares marca "Reservado" en la ficha (194 de 705
avisos al 2026-09-08) y ningún otro portal lo publica: es lo más cercano a una transacción que tiene el
corpus. Si el badge de brecha mide algo real, lo reservado deberia estar **más en precio** que lo que
sigue colgado.

No es un experimento: "reservado" no es "vendido" (puede caerse), es un corte de un momento y no un
seguimiento, y puede haber confusión (las reservadas podrían ser más nuevas o de zonas más líquidas).
Se reporta como evidencia observacional, con su test y su n.

    venv\\Scripts\\python.exe -m scripts.medir_reservados
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, "src")

from propia.db.connection import connect  # noqa: E402

SALIDA = Path("docs/presentacion2/reservados.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brecha", default=None,
                    help="json de brecha a usar en vez de la columna de la BD (p. ej. la version solo La Plata)")
    ap.add_argument("--salida", default=str(SALIDA))
    args = ap.parse_args()
    with connect() as c, c.cursor() as cur:
        cur.execute("""select reservado, brecha_pct, brecha_flag, precio, tipo, ciudad_norm, portal, id_portal
                       from propiedades
                       where activo and brecha_pct is not null and reservado is not null""")
        filas = cur.fetchall()
        cur.execute("select count(*) from propiedades where activo and reservado")
        n_reservados = cur.fetchone()[0]
        if args.brecha:
            cur.execute("select reservado, portal, id_portal from propiedades where activo and reservado is not null")
            marcados = {(r[1], str(r[2])): r[0] for r in cur.fetchall()}
    banda = json.loads(Path(args.brecha or "data/processed/brecha.json").read_text(encoding="utf-8"))["banda"]
    if args.brecha:
        # misma prueba, con la brecha de otro modelo: solo cambia de donde sale el desvio de cada aviso
        props = json.loads(Path(args.brecha).read_text(encoding="utf-8"))["propiedades"]
        filas = [(marcados[k], r["gap_pct"]) for r in props if (k := (r["portal"], str(r["id_portal"]))) in marcados]
        n_reservados = sum(1 for f in filas if f[0])

    a = np.array([float(f[1]) for f in filas if f[0]])          # reservados
    b = np.array([float(f[1]) for f in filas if not f[0]])      # siguen en venta
    if len(a) < 20 or len(b) < 20:
        print(f"muy pocos casos (reservados {len(a)}, en venta {len(b)}): no se reporta")
        return

    # Dos colas: la pregunta es "¿difieren?", no "¿son menores?". Hasta el 2026-10-08 se reportaba
    # la prueba de una cola (alternative="less"), que da la mitad del p y sobrevende el resultado;
    # se conserva como dato aparte para poder comparar con las mediciones anteriores.
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    _, p_una_cola = stats.mannwhitneyu(a, b, alternative="less")
    def reparto(x):
        sobre = float((x > banda).mean() * 100)
        bajo = float((x < -banda).mean() * 100)
        return {"sobre": round(sobre), "en": round(100 - sobre - bajo), "bajo": round(bajo)}

    res = {
        "fecha": str(np.datetime64("today")),
        "banda_neutra": banda,
        "n_reservados_activos": int(n_reservados),
        "reservados": {"n": len(a), "mediana": round(float(np.median(a)), 1), "media": round(float(a.mean()), 1),
                       "p25": round(float(np.percentile(a, 25)), 1), "p75": round(float(np.percentile(a, 75)), 1),
                       "reparto": reparto(a)},
        "en_venta": {"n": len(b), "mediana": round(float(np.median(b)), 1), "media": round(float(b.mean()), 1),
                     "p25": round(float(np.percentile(b, 25)), 1), "p75": round(float(np.percentile(b, 75)), 1),
                     "reparto": reparto(b)},
        "mannwhitney_p": round(float(p), 4),
        "mannwhitney_p_una_cola": round(float(p_una_cola), 4),
        "diferencia_mediana_pp": round(float(np.median(a) - np.median(b)), 1),
    }
    print(f"banda neutra ±{banda}%  |  reservados activos en la BD: {n_reservados}")
    for k in ("reservados", "en_venta"):
        d = res[k]
        print(f"  {k:11} n={d['n']:4}  mediana {d['mediana']:+6.1f}%  media {d['media']:+6.1f}%  "
              f"p25 {d['p25']:+6.1f}  p75 {d['p75']:+6.1f}  |  sobre/en/bajo {d['reparto']['sobre']}/{d['reparto']['en']}/{d['reparto']['bajo']}")
    print(f"  Mann-Whitney (dos colas): p = {res['mannwhitney_p']}  |  una cola (reservados < en venta): "
          f"p = {res['mannwhitney_p_una_cola']}")
    print(f"  diferencia de medianas: {res['diferencia_mediana_pp']:+.1f} pp")
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"escrito {salida}")


if __name__ == "__main__":
    main()
