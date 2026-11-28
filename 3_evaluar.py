"""
PASO 3 - Prueba externa: audios de personas que NO estuvieron en el entrenamiento.

Uso:
    python 3_evaluar.py --reales audios/prueba/reales --clonadas audios/prueba/clones/whatsapp

Muestra el veredicto por archivo y la matriz de confusion por ventanas de 1 s.
"""
import argparse
import json
import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow import keras

import comun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reales", nargs="+", default=["audios/prueba/reales"])
    ap.add_argument("--clonadas", nargs="+", default=["audios/prueba/clones/whatsapp"])
    ap.add_argument("--modelo", default="modelo_voz.keras")
    ap.add_argument("--simular-llamada", action="store_true",
                    help="recomprimir con Opus antes de evaluar (calidad de llamada)")
    ap.add_argument("--salida", default="resultados/prueba_externa.json")
    a = ap.parse_args()

    modelo = keras.models.load_model(a.modelo)
    vp = vn = fp = fn = 0
    archivos = []
    for etiqueta, carpetas in ((0, a.reales), (1, a.clonadas)):
        for carpeta in carpetas:
            for ruta in comun.listar_audios(carpeta):
                audio = comun.cargar_audio(ruta, simular_llamada=a.simular_llamada)
                X = comun.espectrogramas(comun.cortar_ventanas(audio))
                if len(X) == 0:
                    continue
                prob = modelo.predict(X, batch_size=128, verbose=0)[:, 0]
                pred = prob >= 0.5
                if etiqueta == 1:
                    vp += int(pred.sum()); fn += int((~pred).sum())
                else:
                    fp += int(pred.sum()); vn += int((~pred).sum())
                veredicto = int(prob.mean() >= 0.5)
                archivos.append({"archivo": ruta, "verdad": comun.CLASES[etiqueta],
                                 "veredicto": comun.CLASES[veredicto],
                                 "prob_clonada": float(prob.mean()), "ventanas": int(len(X))})
                marca = "OK " if veredicto == etiqueta else "MAL"
                print(f"[{marca}] verdad={comun.CLASES[etiqueta]:8s} "
                      f"dijo={comun.CLASES[veredicto]:8s} p(clon)={prob.mean():.2f}  {ruta}")
    if not archivos:
        raise SystemExit("No encontre audios para evaluar.")

    div = lambda x, y: float(x) / y if y else 0.0
    prec, rec = div(vp, vp + fp), div(vp, vp + fn)
    m = {"VP": vp, "VN": vn, "FP": fp, "FN": fn,
         "accuracy": div(vp + vn, vp + vn + fp + fn), "precision": prec, "recall": rec,
         "especificidad": div(vn, vn + fp), "f1": div(2 * prec * rec, prec + rec),
         "archivos_correctos": sum(x["verdad"] == x["veredicto"] for x in archivos),
         "archivos_total": len(archivos)}
    print("\n=== PRUEBA EXTERNA (por ventanas de 1 s) ===")
    print(f"                 dijo real   dijo clonada")
    print(f"verdad real      {vn:9d}   {fp:12d}")
    print(f"verdad clonada   {fn:9d}   {vp:12d}")
    for k in ("accuracy", "precision", "recall", "especificidad", "f1"):
        print(f"  {k:14s} {m[k]:.4f}")
    print(f"  archivos bien clasificados: {m['archivos_correctos']} de {m['archivos_total']}")
    os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
    with open(a.salida, "w", encoding="utf-8") as f:
        json.dump({"metricas": m, "archivos": archivos}, f, indent=2, ensure_ascii=False)
    print("Guardado en", a.salida)


if __name__ == "__main__":
    main()
