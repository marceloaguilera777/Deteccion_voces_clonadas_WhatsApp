import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

def bloque(x, filtros):
    x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
    x = layers.GroupNormalization(groups=8)(x)
    x = layers.ReLU()(x)
    return layers.MaxPooling2D(2)(x)

def crear_modelo():
    entrada = keras.Input(shape=(98, 64, 1))
    x = bloque(entrada, 16)
    x = bloque(x, 32)
    x = bloque(x, 64)
    x = bloque(x, 96)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(32, activation="relu")(x)
    salida = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(entrada, salida)

if __name__ == "__main__":
    modelo = crear_modelo()
    modelo.summary()

    # Probamos la red SIN entrenar con 3 fotos de verdad
    datos = np.load("dataset.npz")
    X, y = datos["X"], datos["y"]
    prueba = X[[0, 500, 1500]]
    print("\nPredicciones sin entrenar:", modelo.predict(prueba, verbose=0).ravel())
    print("Respuestas correctas:     ", y[[0, 500, 1500]])