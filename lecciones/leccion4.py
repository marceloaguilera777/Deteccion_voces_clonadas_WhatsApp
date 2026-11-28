import os
import numpy as np
from herramientas import cargar_audio, espectrograma_mel

def cortar(audio):
    """Pedazos de 1 s que avanzan de 0.5 s en 0.5 s, sin los silencios."""
    pedazos = [audio[i:i + 16000] for i in range(0, len(audio) - 16000 + 1, 8000)]
    pedazos = np.array(pedazos)
    volumen = np.sqrt((pedazos ** 2).mean(axis=1))          # que tan fuerte suena cada pedazo
    limite = max(0.003, 0.15 * np.percentile(volumen, 95))
    return pedazos[volumen > limite]                         # botamos los que casi no suenan

def quien_es(archivo):
    """real_andreu.mpeg -> andreu   |   xtts_andreu_3.mp3.mpeg -> andreu"""
    return archivo.split(".")[0].split("_")[1]

X, y, personas = [], [], []
for carpeta, etiqueta in [("../audios/reales", 0), ("../audios/clon_xtts/whatsapp", 1)]:
    for archivo in sorted(os.listdir(carpeta)):
        audio = cargar_audio(os.path.join(carpeta, archivo))
        pedazos = cortar(audio)
        for p in pedazos:
            X.append(espectrograma_mel(p))
            y.append(etiqueta)
            personas.append(quien_es(archivo))
        print(f"{archivo:28s} -> {len(pedazos)} pedazos")

X = np.array(X, dtype=np.float32)[..., None]   # el [..., None] agrega el "canal" (como foto en blanco y negro)
y = np.array(y)
personas = np.array(personas)

print("\nForma de X:", X.shape)
print("Reales:", (y == 0).sum(), "| Clonadas:", (y == 1).sum())
print("Personas:", sorted(set(personas)))
np.savez_compressed("dataset.npz", X=X, y=y, personas=personas)
print("Guardado dataset.npz")