import numpy as np
import matplotlib.pyplot as plt
import imageio_ffmpeg, subprocess

# Leer el audio (igual que la leccion 1)
ruta = "../audios/reales/real_andreu.mpeg"
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
salida = subprocess.run([ffmpeg, "-v", "error", "-i", ruta, "-f", "f32le",
                         "-ac", "1", "-ar", "16000", "-"], stdout=subprocess.PIPE)
audio = np.frombuffer(salida.stdout, dtype=np.float32)

# 1) Sacar un pedacito de 25 ms (400 muestras) en medio de una silaba
inicio = 16000*5 + 6000          # segundo 5 + 6000 muestras (el pico de tu grafico)
trama = audio[inicio : inicio + 400]

# 2) Ventana de Hann: suaviza los bordes para que Fourier no invente frecuencias
ventana = np.hanning(400)
trama_suave = trama * ventana

# 3) La transformada de Fourier (FFT)
espectro = np.fft.rfft(trama_suave, n=512)       # numeros complejos
magnitud = np.abs(espectro)                      # cuanto pesa cada frecuencia
frecuencias = np.fft.rfftfreq(512, d=1/16000)    # en Hz

print("Cantidad de frecuencias:", len(frecuencias))
print("Separacion entre frecuencias:", frecuencias[1], "Hz")
print("Frecuencia mas fuerte:", frecuencias[np.argmax(magnitud)], "Hz")

# 4) Graficar: arriba la trama, abajo su espectro
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6))
a.plot(trama, label="original"); a.plot(trama_suave, label="con ventana de Hann")
a.set_title("Trama de 25 ms (tiempo)"); a.legend()
b.plot(frecuencias, 20*np.log10(magnitud + 1e-6))
b.set_title("Su transformada de Fourier"); b.set_xlabel("frecuencia (Hz)"); b.set_ylabel("dB")
plt.tight_layout(); plt.show()