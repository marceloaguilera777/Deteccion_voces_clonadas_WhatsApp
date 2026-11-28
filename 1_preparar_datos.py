"""
PASO 1 - Preparar los datos.

Lee los audios reales y clonados, los corta en ventanas de 1 segundo, bota los
silencios, saca el espectrograma de cada ventana y guarda todo en datos.npz.

Uso (desde la carpeta del proyecto):
    python 1_preparar_datos.py --reales audios/reales --clonadas audios/clon_xtts

Puedes pasar varias carpetas por clase:
    python 1_preparar_datos.py --reales audios/reales capturas/reales ^
                               --clonadas audios/clon_xtts capturas/clonadas
"""
import argparse
import collections

import numpy as np

import comun


def procesar(carpetas, etiqueta, simular, X, y, hablantes, origen):
    for carpeta in carpetas:
        rutas = comun.listar_audios(carpeta)
        if not rutas:
            print(f"  [OJO] no encontre audios en: {carpeta}")
        for ruta in rutas:
            quien = comun.hablante_de(ruta, carpeta)
            versiones = [False, True] if simular else [False]
            for llamada in versiones:
                try:
                    audio = comun.cargar_audio(ruta, simular_llamada=llamada)
                except RuntimeError as e:
                    print("  [ERROR]", e)
                    continue
                ventanas = comun.cortar_ventanas(audio)
                if len(ventanas) == 0:
                    continue
                X.append(comun.espectrogramas(ventanas))
                y += [etiqueta] * len(ventanas)
                hablantes += [quien] * len(ventanas)
                origen += [ruta + ("|llamada" if llamada else "")] * len(ventanas)
            print(f"  {comun.CLASES[etiqueta]:8s} {quien:12s} {ruta}")


def main():
    ap = argparse.ArgumentParser(description="Convierte los audios en datos.npz")
    ap.add_argument("--reales", nargs="+", default=["audios/reales"])
    ap.add_argument("--clonadas", nargs="+", default=["audios/clon_xtts"])
    ap.add_argument("--salida", default="datos.npz")
    ap.add_argument("--sin-simular-llamada", action="store_true",
                    help="no agregar la copia recomprimida con Opus (calidad de llamada)")
    a = ap.parse_args()
    simular = not a.sin_simular_llamada

    X, y, hablantes, origen = [], [], [], []
    print("Leyendo voces REALES...")
    procesar(a.reales, 0, simular, X, y, hablantes, origen)
    print("Leyendo voces CLONADAS...")
    procesar(a.clonadas, 1, simular, X, y, hablantes, origen)
    if not X:
        raise SystemExit("No se encontro ningun audio. Revisa las carpetas.")

    X = np.concatenate(X)
    y = np.array(y, np.int64)
    hablantes = np.array(hablantes)
    np.savez_compressed(a.salida, X=X, y=y, hablante=hablantes, origen=np.array(origen))

    print("\n================ RESUMEN ================")
    print(f"Ventanas totales: {len(y)}   forma de cada una: {X.shape[1:]}")
    cuenta = collections.Counter(zip(hablantes, y))
    print(f"{'persona':14s}{'real':>8s}{'clonada':>10s}")
    for h in sorted(set(hablantes)):
        print(f"{h:14s}{cuenta[(h, 0)]:8d}{cuenta[(h, 1)]:10d}")
    print(f"{'TOTAL':14s}{int((y == 0).sum()):8d}{int((y == 1).sum()):10d}")
    print("\nRevisa que cada persona tenga ventanas en LAS DOS columnas.")
    print("Si un nombre salio raro, renombra el archivo o mete sus audios en una")
    print("subcarpeta con el nombre de la persona.")
    print(f"\nGuardado en {a.salida}")


if __name__ == "__main__":
    main()
