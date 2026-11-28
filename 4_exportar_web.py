"""
PASO 5 - Exportar la red para el celular.

Guarda los pesos de modelo_voz.keras en web/modelo_web.json para que la pagina
web/index.html haga la MISMA cuenta en JavaScript, dentro del celular.

Uso:
    python 4_exportar_web.py
    python 4_exportar_web.py --modelo ../learning/mi_modelo.keras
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
    ap.add_argument("--modelo", default="modelo_voz.keras")
    a = ap.parse_args()
    modelo = keras.models.load_model(a.modelo)
    capas = []
    for capa in modelo.layers:
        tipo = type(capa).__name__
        w = [np.asarray(x, np.float32) for x in capa.get_weights()]
        if tipo == "Conv2D":
            capas.append({"tipo": "conv", "kernel": w[0].round(6).ravel().tolist(),
                          "forma": list(w[0].shape)})
        elif tipo == "GroupNormalization":
            capas.append({"tipo": "groupnorm", "grupos": capa.groups, "eps": capa.epsilon,
                          "gamma": w[0].round(6).tolist(), "beta": w[1].round(6).tolist()})
        elif tipo == "ReLU":
            capas.append({"tipo": "relu"})
        elif tipo == "MaxPooling2D":
            capas.append({"tipo": "maxpool"})
        elif tipo == "GlobalAveragePooling2D":
            capas.append({"tipo": "gap"})
        elif tipo == "Dense":
            capas.append({"tipo": "dense", "W": w[0].round(6).ravel().tolist(), "forma": list(w[0].shape),
                          "b": w[1].round(6).tolist(), "activacion": capa.get_config()["activation"]})
    datos = {"sr": comun.SR, "n_fft": comun.N_FFT, "largo_trama": comun.LARGO_TRAMA,
             "salto_trama": comun.SALTO_TRAMA, "n_mels": comun.N_MELS, "f_min": comun.F_MIN,
             "f_max": comun.F_MAX, "n_tramas": comun.N_TRAMAS, "capas": capas}
    os.makedirs("web", exist_ok=True)
    with open("web/modelo_web.json", "w") as f:
        json.dump(datos, f, separators=(",", ":"))
    print("Guardado web/modelo_web.json con", len(capas), "capas")


if __name__ == "__main__":
    main()
