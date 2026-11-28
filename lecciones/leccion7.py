import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from leccion5 import crear_modelo
from herramientas import cargar_audio, espectrograma_mel

datos = np.load("dataset.npz")
X, y, personas = datos["X"], datos["y"], datos["personas"]

# ---- 3 grupos ----
val = personas == "marco"
pru = personas == "german"
ent = ~val & ~pru
print("Entrenamiento:", ent.sum(), "| Validacion (Marco):", val.sum(), "| Prueba (German):", pru.sum())

# ---- Truco 2: aumento de datos ----
def aumentar(foto, etiqueta):
    cambiada = tf.roll(foto, tf.random.uniform([], -10, 11, tf.int32), axis=0)       # correr en el tiempo
    f0 = tf.random.uniform([], 0, 56, tf.int32)
    tapa = tf.concat([tf.ones([f0]), tf.zeros([8]), tf.ones([64 - f0 - 8])], 0)       # tapar 8 bandas
    cambiada = cambiada * tapa[None, :, None]
    cambiada = cambiada + tf.random.normal(tf.shape(foto), stddev=0.1)              # ruido
    foto = tf.cond(tf.random.uniform([]) < 0.5, lambda: cambiada, lambda: foto)       # solo a la mitad
    return foto, etiqueta

datos_ent = (tf.data.Dataset.from_tensor_slices((X[ent], y[ent].astype("float32")))
             .shuffle(2000, seed=67).map(aumentar).batch(32))

# ---- Truco 1: early stopping ----
parar = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

keras.utils.set_random_seed(67)
modelo = crear_modelo()
modelo.compile(optimizer=keras.optimizers.Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])
modelo.fit(datos_ent, validation_data=(X[val], y[val]), epochs=40, callbacks=[parar])
print("Mejor epoca:", parar.best_epoch + 1)

# ---- Evaluar con German (nunca visto) ----
def matriz(verdad, prob):
    pred = (prob >= 0.5).astype(int)
    VP = ((verdad == 1) & (pred == 1)).sum(); VN = ((verdad == 0) & (pred == 0)).sum()
    FP = ((verdad == 0) & (pred == 1)).sum(); FN = ((verdad == 1) & (pred == 0)).sum()
    print(f"                dijo real  dijo clon")
    print(f"era real        {VN:9d}  {FP:9d}")
    print(f"era clon        {FN:9d}  {VP:9d}")
    print(f"Exactitud: {(VP + VN) / len(verdad):.1%}   Precision: {VP / max(VP + FP, 1):.1%}   Recall: {VP / max(VP + FN, 1):.1%}")

print("\n=== PRUEBA: German ===")
matriz(y[pru], modelo.predict(X[pru], verbose=0).ravel())

# ---- Prueba externa: tu abu, mami y papi ----
def cortar(audio):
    p = np.array([audio[i:i + 16000] for i in range(0, len(audio) - 16000 + 1, 8000)])
    vol = np.sqrt((p ** 2).mean(axis=1))
    return p[vol > max(0.003, 0.15 * np.percentile(vol, 95))]

Xe, ye = [], []
for carpeta, etiqueta in [("../audios/prueba/reales", 0), ("../audios/prueba/clones/whatsapp", 1)]:
    for archivo in sorted(os.listdir(carpeta)):
        fotos = [espectrograma_mel(p) for p in cortar(cargar_audio(os.path.join(carpeta, archivo)))]
        Xe += fotos; ye += [etiqueta] * len(fotos)
print("\n=== PRUEBA EXTERNA: abu, mami, papi ===")
matriz(np.array(ye), modelo.predict(np.array(Xe)[..., None], verbose=0).ravel())

modelo.save("mi_modelo.keras")