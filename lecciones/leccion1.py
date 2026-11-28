import numpy as np
import matplotlib.pyplot as plt
import imageio_ffmpeg, subprocess

# 1) Leer el audio como numeros (ffmpeg lo convierte a 16 kHz, mono)
ruta = "../audios/reales/real_andreu.mpeg"
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
salida = subprocess.run([ffmpeg, "-v", "error", "-i", ruta, "-f", "f32le",
                         "-ac", "1", "-ar", "16000", "-"], stdout=subprocess.PIPE)
audio = np.frombuffer(salida.stdout, dtype=np.float32)

# 2) Ver que tenemos
print("Cantidad de muestras:", len(audio))
print("Duracion en segundos:", len(audio) / 16000)
print("Primeros 10 numeros:", audio[:10])

# 3) Graficar 1 segundo
un_segundo = audio[16000*5 : 16000*6]      # del segundo 5 al 6
plt.plot(un_segundo)
plt.title("1 segundo de la voz de Andreu")
plt.xlabel("muestra"); plt.ylabel("amplitud")
plt.show()