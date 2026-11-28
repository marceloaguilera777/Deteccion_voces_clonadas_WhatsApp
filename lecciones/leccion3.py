import numpy as np
import matplotlib.pyplot as plt
from herramientas import cargar_audio

audio = cargar_audio("../audios/reales/real_andreu.mpeg")
un_segundo = audio[16000*5 : 16000*6]           # 16000 muestras

# ---- A) Fourier a muchos pedacitos seguidos ----
LARGO = 400     # cada pedacito dura 25 ms
SALTO = 160     # avanzamos 10 ms (se enciman un poco)
ventana = np.hanning(LARGO)

columnas = []
for inicio in range(0, len(un_segundo) - LARGO + 1, SALTO):
    trama = un_segundo[inicio : inicio + LARGO] * ventana
    potencia = np.abs(np.fft.rfft(trama, n=512)) ** 2   # Fourier de esa trama
    columnas.append(potencia)

espectrograma = np.array(columnas)               # (tramas, frecuencias)
print("Forma del espectrograma:", espectrograma.shape)

# ---- B) Logaritmo: el oido escucha en escala logaritmica ----
espectrograma_log = np.log(espectrograma + 1e-6)

# ---- Graficar los dos ----
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
a.imshow(espectrograma.T, origin="lower", aspect="auto", extent=[0, 1, 0, 8000])
a.set_title("Sin logaritmo"); a.set_xlabel("tiempo (s)"); a.set_ylabel("frecuencia (Hz)")
b.imshow(espectrograma_log.T, origin="lower", aspect="auto", extent=[0, 1, 0, 8000])
b.set_title("Con logaritmo"); b.set_xlabel("tiempo (s)")
plt.tight_layout(); plt.show()