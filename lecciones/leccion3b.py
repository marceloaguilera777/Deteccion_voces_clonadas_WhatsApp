import numpy as np
import matplotlib.pyplot as plt
from herramientas import cargar_audio

def filtros_mel(n_mels=64, n_fft=512, sr=16000, fmin=50, fmax=7600):
    """64 triangulitos que juntan frecuencias como el oido."""
    a_mel = lambda f: 2595 * np.log10(1 + f / 700)
    a_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    bordes = a_hz(np.linspace(a_mel(fmin), a_mel(fmax), n_mels + 2))
    frec = np.linspace(0, sr / 2, n_fft // 2 + 1)
    banco = np.zeros((len(frec), n_mels))
    for m in range(n_mels):
        sube = (frec - bordes[m]) / (bordes[m + 1] - bordes[m])
        baja = (bordes[m + 2] - frec) / (bordes[m + 2] - bordes[m + 1])
        banco[:, m] = np.maximum(0, np.minimum(sube, baja))
    return banco

BANCO = filtros_mel()

def espectrograma_mel(un_segundo):
    columnas = []
    for i in range(0, len(un_segundo) - 400 + 1, 160):
        trama = un_segundo[i:i + 400] * np.hanning(400)
        columnas.append(np.abs(np.fft.rfft(trama, n=512)) ** 2)
    pot = np.array(columnas)                  # (98, 257)
    mel = np.log(pot @ BANCO + 1e-6)          # (98, 64)  <- juntamos en 64 bandas
    return (mel - mel.mean()) / mel.std()     # normalizar

real = cargar_audio("../audios/reales/real_andreu.mpeg")[16000*5 : 16000*6]
clon = cargar_audio("../audios/clon_xtts/whatsapp/xtts_andreu_1.mp3.mpeg")[16000*2 : 16000*3]

E_real, E_clon = espectrograma_mel(real), espectrograma_mel(clon)
print("Forma final:", E_real.shape)

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
a.imshow(E_real.T, origin="lower", aspect="auto", extent=[0, 1, 0, 64]); a.set_title("Andreu REAL")
b.imshow(E_clon.T, origin="lower", aspect="auto", extent=[0, 1, 0, 64]); b.set_title("Andreu CLONADO")
a.set_ylabel("banda mel"); a.set_xlabel("tiempo (s)"); b.set_xlabel("tiempo (s)")
plt.tight_layout(); plt.show()