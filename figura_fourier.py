"""
Figura para el paper: como se usa Fourier en el proyecto.

Para una voz REAL y una CLONADA de la misma persona muestra:
  fila 1: la onda en el tiempo (1 segundo de audio muestreado a 16 kHz)
  fila 2: la Transformada Discreta de Fourier de UNA trama de 25 ms
  fila 3: el espectrograma log-mel (la FFT repetida 98 veces) que entra a la CNN

Uso:
    python figura_fourier.py --real ../audios/reales/real_andreu.mpeg ^
                             --clonada ../audios/clon_xtts/whatsapp/xtts_andreu_1.mp3.mpeg
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import comun

AZUL, NARANJA = "#2a78d6", "#eb6834"      # real, clonada
TINTA, TENUE = "#0b0b0b", "#52514e"


def mejor_ventana(ruta):
    """La ventana de 1 s con mas energia (para no graficar un silencio)."""
    v = comun.cortar_ventanas(comun.cargar_audio(ruta))
    if len(v) == 0:
        raise SystemExit("No hay voz en " + ruta)
    return v[np.argsort((v ** 2).mean(axis=1))[len(v) * 3 // 4]]


def trama_fft(ventana):
    """FFT de la trama de 25 ms con mas energia: devuelve (frecuencias Hz, magnitud dB)."""
    tramas = ventana[comun._IDX]
    trama = tramas[np.argmax((tramas ** 2).sum(axis=1))] * comun._HANN
    X = np.fft.rfft(trama, comun.N_FFT)                 # <- transformada discreta de Fourier
    frec = np.fft.rfftfreq(comun.N_FFT, 1.0 / comun.SR)
    return frec, 20 * np.log10(np.abs(X) + 1e-6)


def logmel(ventana):
    tramas = ventana[comun._IDX] * comun._HANN
    pot = np.abs(np.fft.rfft(tramas, comun.N_FFT, axis=-1)) ** 2
    return np.log(pot @ comun._BANCO + 1e-6).T          # (64 mels, 98 tramas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--clonada", required=True)
    ap.add_argument("--salida", default="resultados/figura_fourier.png")
    a = ap.parse_args()

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TENUE, "axes.labelcolor": TENUE,
                         "xtick.color": TENUE, "ytick.color": TENUE, "text.color": TINTA,
                         "axes.spines.top": False, "axes.spines.right": False})
    titulos = ("a) Señal en el tiempo: 1 s muestreado a 16 kHz",
               "b) Transformada discreta de Fourier de una trama de 25 ms",
               "c) Espectrograma log-mel: la FFT de 98 tramas, entrada de la CNN")
    fig = plt.figure(figsize=(9, 8.2), layout="constrained")
    ejes = np.empty((3, 2), dtype=object)
    for fila, sub in enumerate(fig.subfigures(3, 1, hspace=0.06)):
        sub.suptitle(titulos[fila], x=0.01, ha="left", fontsize=10, color=TENUE)
        ejes[fila, :] = sub.subplots(1, 2, sharey=True)
    t = np.arange(comun.SR) / comun.SR
    mels = []
    for col, (ruta, nombre, color) in enumerate(((a.real, "Voz real", AZUL),
                                                 (a.clonada, "Voz clonada (XTTS-v2)", NARANJA))):
        v = mejor_ventana(ruta)
        v = v / (np.abs(v).max() + 1e-9)
        ejes[0, col].plot(t, v, color=color, linewidth=0.6)
        ejes[0, col].set_title(nombre, fontsize=10.5, fontweight="bold", loc="left")
        ejes[0, col].set_xlabel("tiempo (s)")
        ejes[0, col].set_xlim(0, 1)

        frec, db = trama_fft(v)
        ejes[1, col].plot(frec / 1000, db, color=color, linewidth=1.2)
        ejes[1, col].set_xlabel("frecuencia (kHz)")
        ejes[1, col].set_xlim(0, 8)
        ejes[1, col].grid(alpha=0.25, linewidth=0.5)
        mels.append(logmel(v))

    vmin = min(m.min() for m in mels)
    vmax = max(m.max() for m in mels)
    for col, m in enumerate(mels):
        im = ejes[2, col].imshow(m, origin="lower", aspect="auto", cmap="Blues",
                                 extent=[0, 1, 0, comun.N_MELS], vmin=vmin, vmax=vmax)
        ejes[2, col].set_xlabel("tiempo (s)")
    ejes[0, 0].set_ylabel("amplitud")
    ejes[1, 0].set_ylabel("magnitud (dB)")
    ejes[2, 0].set_ylabel("banda mel")
    fig.colorbar(im, ax=list(ejes[2, :]), pad=0.015, label="log-energía")
    os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
    fig.savefig(a.salida, dpi=220, facecolor="white")
    print("Figura guardada en", a.salida)


if __name__ == "__main__":
    main()
