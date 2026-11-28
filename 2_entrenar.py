"""
PASO 2 - Entrenar la red neuronal DESDE CERO (sin Teachable Machine).

Que hace:
  A) Validacion cruzada "dejando una persona afuera": entrena con 5 personas y
     prueba con la que nunca escucho; repite con cada una. Esos son los numeros
     honestos para el paper (matriz de confusion, accuracy, precision, recall, F1).
  B) Entrena el modelo final con TODAS las personas y lo guarda en modelo_voz.keras

Uso:
    python 2_entrenar.py
    python 2_entrenar.py --epocas 40 --sin-cv     (solo el modelo final, mas rapido)

Salidas en la carpeta resultados/:
    curvas.png, matriz_confusion.png, metricas.json, arquitectura.txt
"""
import argparse
import json
import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import comun

SEMILLA = 67


# ------------------------------- la red ----------------------------------------
def bloque_conv(x, filtros):
    """Convolucion 3x3 -> normalizacion -> ReLU -> reducir a la mitad."""
    x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
    x = layers.GroupNormalization(groups=8)(x)   # normaliza igual al entrenar y al usar
    x = layers.ReLU()(x)
    return layers.MaxPooling2D(2)(x)


def crear_modelo():
    """
    CNN chiquita. Entrada: espectrograma (98 tramas x 64 mels x 1 canal).
    Salida: 1 neurona sigmoide = probabilidad de que la voz sea CLONADA.
    """
    entrada = keras.Input(shape=comun.FORMA_ENTRADA, name="espectrograma")
    x = bloque_conv(entrada, 16)     # detecta bordes/patrones simples
    x = bloque_conv(x, 32)           # combina patrones
    x = bloque_conv(x, 64)
    x = bloque_conv(x, 96)
    x = layers.GlobalAveragePooling2D()(x)      # resume toda la "foto" en 96 numeros
    x = layers.Dropout(0.4)(x)                  # apaga neuronas al azar: evita memorizar
    x = layers.Dense(32, activation="relu")(x)
    salida = layers.Dense(1, activation="sigmoid", name="prob_clonada")(x)
    modelo = keras.Model(entrada, salida, name="cnn_voz_clonada")
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss="binary_crossentropy",
                   metrics=["accuracy"])
    return modelo


# --------------------------- aumento de datos ----------------------------------
def aumentar(x, y):
    """Variaciones al azar para que la red no memorice: correr en el tiempo,
    tapar una franja de frecuencias, tapar un rato de tiempo y meter ruido."""
    x = tf.roll(x, tf.random.uniform([], -10, 11, tf.int32), axis=0)
    f = tf.random.uniform([], 0, 9, tf.int32)
    f0 = tf.random.uniform([], 0, comun.N_MELS - f, tf.int32)
    mf = tf.concat([tf.ones([f0]), tf.zeros([f]), tf.ones([comun.N_MELS - f0 - f])], 0)
    t = tf.random.uniform([], 0, 13, tf.int32)
    t0 = tf.random.uniform([], 0, comun.N_TRAMAS - t, tf.int32)
    mt = tf.concat([tf.ones([t0]), tf.zeros([t]), tf.ones([comun.N_TRAMAS - t0 - t])], 0)
    aum = x * mf[None, :, None] * mt[:, None, None]
    aum = aum + tf.random.normal(tf.shape(x), stddev=tf.random.uniform([], 0.0, 0.1))
    # la mitad de las veces pasa el ejemplo limpio, tal cual llegara al usar la app
    x = tf.cond(tf.random.uniform([]) < 0.5, lambda: aum, lambda: x)
    return x, y


def dataset(X, y, entrenar, lote):
    ds = tf.data.Dataset.from_tensor_slices((X, y.astype(np.float32)[:, None]))
    if entrenar:
        ds = ds.shuffle(len(X), seed=SEMILLA, reshuffle_each_iteration=True)
        ds = ds.map(aumentar, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(lote).prefetch(tf.data.AUTOTUNE)


def pesos_de_clase(y):
    """Si hay mas ventanas de una clase, la otra pesa mas (para equilibrar)."""
    n0, n1 = (y == 0).sum(), (y == 1).sum()
    return {0: len(y) / (2.0 * max(n0, 1)), 1: len(y) / (2.0 * max(n1, 1))}


def entrenar(X, y, epocas, lote, Xv=None, yv=None, verbose=2):
    keras.utils.set_random_seed(SEMILLA)
    modelo = crear_modelo()
    val = dataset(Xv, yv, False, lote) if Xv is not None else None
    h = modelo.fit(dataset(X, y, True, lote), validation_data=val, epochs=epocas,
                   class_weight=pesos_de_clase(y), verbose=verbose)
    return modelo, h.history


# ------------------------------- metricas --------------------------------------
def metricas(y, pred):
    vp = int(((y == 1) & (pred == 1)).sum())
    vn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    div = lambda a, b: float(a) / b if b else 0.0
    prec, rec = div(vp, vp + fp), div(vp, vp + fn)
    return {"VP": vp, "VN": vn, "FP": fp, "FN": fn,
            "accuracy": div(vp + vn, len(y)), "precision": prec, "recall": rec,
            "especificidad": div(vn, vn + fp), "f1": div(2 * prec * rec, prec + rec)}


def graficar(historias, m, carpeta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.8))
    for eje, clave, titulo in ((ejes[0], "accuracy", "Exactitud"), (ejes[1], "loss", "Pérdida")):
        for nombre, estilo, etiqueta in ((clave, "-", "entrenamiento"),
                                         ("val_" + clave, "--", "validación (persona nueva)")):
            curvas = [h[nombre] for h in historias if nombre in h]
            if curvas:
                eje.plot(np.arange(1, len(curvas[0]) + 1), np.mean(curvas, axis=0),
                         estilo, label=etiqueta, linewidth=2)
        eje.set_title(titulo)
        eje.set_xlabel("época")
        eje.grid(alpha=0.3)
        eje.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "curvas.png"), dpi=200)
    plt.close(fig)

    if m:
        cm = np.array([[m["VN"], m["FP"]], [m["FN"], m["VP"]]])
        fig, eje = plt.subplots(figsize=(4.2, 3.8))
        eje.imshow(cm, cmap="Blues")
        eje.set_xticks([0, 1], ["real", "clonada"])
        eje.set_yticks([0, 1], ["real", "clonada"])
        eje.set_xlabel("predicción de la red")
        eje.set_ylabel("verdad")
        for i in range(2):
            for j in range(2):
                eje.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout()
        fig.savefig(os.path.join(carpeta, "matriz_confusion.png"), dpi=200)
        plt.close(fig)


# --------------------------------- main ----------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Entrena la CNN desde cero")
    ap.add_argument("--datos", default="datos.npz")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--sin-cv", action="store_true", help="saltar la validacion por persona")
    ap.add_argument("--modelo", default="modelo_voz.keras")
    ap.add_argument("--resultados", default="resultados")
    a = ap.parse_args()

    d = np.load(a.datos, allow_pickle=False)
    X, y, hab = d["X"], d["y"], d["hablante"]
    os.makedirs(a.resultados, exist_ok=True)
    print(f"Datos: {len(y)} ventanas | reales {int((y == 0).sum())} | clonadas {int((y == 1).sum())}")

    informe = {"epocas": a.epocas, "lote": a.lote, "ventanas": int(len(y)),
               "ventanas_real": int((y == 0).sum()), "ventanas_clonada": int((y == 1).sum())}
    historias, m_total = [], None

    # ---------- A) validacion cruzada dejando una persona afuera ----------
    personas = [p for p in sorted(set(hab))
                if (y[hab == p] == 0).any() and (y[hab == p] == 1).any()]
    if not a.sin_cv and len(personas) >= 3:
        print(f"\n=== A) Validacion por persona ({len(personas)} vueltas) ===")
        y_todo, p_todo, por_persona = [], [], {}
        for p in personas:
            prueba = hab == p
            print(f"\n--- Dejando afuera a: {p} ({int(prueba.sum())} ventanas) ---")
            modelo, h = entrenar(X[~prueba], y[~prueba], a.epocas, a.lote, X[prueba], y[prueba])
            prob = modelo.predict(X[prueba], batch_size=128, verbose=0)[:, 0]
            pred = (prob >= 0.5).astype(int)
            por_persona[p] = metricas(y[prueba], pred)
            print(f"    accuracy con {p}: {por_persona[p]['accuracy']:.3f}")
            y_todo.append(y[prueba]); p_todo.append(pred); historias.append(h)
        m_total = metricas(np.concatenate(y_todo), np.concatenate(p_todo))
        informe["validacion_por_persona"] = por_persona
        informe["validacion_total"] = m_total
        print("\n=== RESULTADO con personas que la red NUNCA escucho ===")
        for k, v in m_total.items():
            print(f"  {k:14s} {v if isinstance(v, int) else round(v, 4)}")
    elif not a.sin_cv:
        print("\n[OJO] Hay menos de 3 personas con voz real Y clonada; salto la validacion.")

    # ---------- B) modelo final con todos los datos ----------
    print("\n=== B) Entrenando el modelo final con TODAS las personas ===")
    modelo, h = entrenar(X, y, a.epocas, a.lote)
    if not historias:
        historias = [h]
    modelo.save(a.modelo)
    informe["accuracy_entrenamiento_final"] = float(h["accuracy"][-1])
    informe["parametros"] = int(modelo.count_params())

    with open(os.path.join(a.resultados, "arquitectura.txt"), "w", encoding="utf-8") as f:
        modelo.summary(print_fn=lambda s: f.write(s + "\n"))
    with open(os.path.join(a.resultados, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(informe, f, indent=2, ensure_ascii=False)
    graficar(historias, m_total, a.resultados)
    print(f"\nListo. Modelo: {a.modelo} ({informe['parametros']} parametros)")
    print(f"Graficas y metricas en la carpeta {a.resultados}/")


if __name__ == "__main__":
    main()
