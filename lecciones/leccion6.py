import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from leccion5 import crear_modelo

datos = np.load("dataset.npz")
X, y, personas = datos["X"], datos["y"], datos["personas"]

# Separar: German para probar, el resto para entrenar
prueba = personas == "german"
X_ent, y_ent = X[~prueba], y[~prueba]
X_pru, y_pru = X[prueba], y[prueba]
print("Entrenamiento:", len(y_ent), "fotos | Prueba (German):", len(y_pru), "fotos")

keras.utils.set_random_seed(67)
modelo = crear_modelo()
modelo.compile(optimizer=keras.optimizers.Adam(0.001),
               loss="binary_crossentropy", metrics=["accuracy"])

historia = modelo.fit(X_ent, y_ent, epochs=20, batch_size=32,
                      validation_data=(X_pru, y_pru), shuffle=True)

# Graficar como aprendio
h = historia.history
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
a.plot(h["accuracy"], label="entrenamiento"); a.plot(h["val_accuracy"], label="German (nunca visto)")
a.set_title("Exactitud"); a.set_xlabel("epoca"); a.legend()
b.plot(h["loss"], label="entrenamiento"); b.plot(h["val_loss"], label="German (nunca visto)")
b.set_title("Perdida"); b.set_xlabel("epoca"); b.legend()
plt.tight_layout(); plt.show()

modelo.save("mi_modelo.keras")
print("Guardado mi_modelo.keras")