# ¿Voz real o clonada? Detector para llamadas de WhatsApp

Proyecto 2 de la materia de Inteligencia Artificial (Ingeniería en Inteligencia Artificial, UCB Santa Cruz).
Es la continuación de [mi proyecto 1](https://github.com/marceloaguilera777/Deteccion_voces_clonadas), que usaba Teachable Machine.

En este proyecto la red neuronal es mía y está **entrenada desde cero**, la señal se procesa con **Fourier** y el
detector funciona **en el celular durante una llamada de WhatsApp**.

**Probarlo:** https://marceloaguilera777.github.io/Deteccion_voces_clonadas_WhatsApp/web/
(abre el link en el celular, pon la llamada en altavoz y aprieta VERIFICAR).

## Cómo funciona

1. El audio se pasa a 16 kHz mono y se corta en ventanas de 1 segundo. Las ventanas en silencio se descartan.
2. **Fourier:** cada segundo se divide en 98 tramas de 25 ms. A cada trama se le aplica una ventana de Hann y la
   FFT de 512 puntos, y el espectro se agrupa en 64 bandas mel (50 a 7600 Hz) con logaritmo.
   Así cada segundo queda como una imagen de 98 × 64.
3. **Red convolucional (CNN)** de 4 bloques (16, 32, 64 y 96 filtros de 3 × 3, normalización por grupos, ReLU y
   max pooling), promedio global, dropout 0,4, una capa densa de 32 y una salida sigmoide.
   Son 82 033 parámetros que empiezan al azar (sin transfer learning).
4. Entrenamiento con Adam (0,001), entropía cruzada binaria, aumento de datos y parada temprana.
5. La página web hace el mismo cálculo en JavaScript con los pesos exportados. El botón VERIFICAR graba 5 s y dice
   **CLONADA** (p ≥ 0,60), **REAL** (p ≤ 0,40) o **DUDOSO**.

## Resultados principales

| Prueba | Exactitud | Sensibilidad (clones detectados) |
|---|---|---|
| Persona de prueba interna | 94,7 % | 89,3 % |
| 3 personas nunca escuchadas | 76,1 % | 74,0 % |
| Proyecto 1 (Teachable Machine), mismas 3 personas | 64,1 % | 52,7 % |
| Clon reproducido por parlante | 59,5 % | 3,2 % |

- En **Android** la página escucha la llamada en altavoz; en **iPhone** no, porque iOS le quita el micrófono al
  navegador durante una llamada.
- El punto débil es el audio que pasa por un parlante: la red casi siempre lo toma como real. El paper explica por qué.

## Estructura

| Carpeta / archivo | Qué es |
|---|---|
| `web/` | La página del celular (`index.html`, `cerebro.js` y los pesos en JSON). `?modelo=b` carga el modelo B |
| `comun.py` | Cargar audio, cortar ventanas y calcular el espectrograma log-mel (Fourier) |
| `1_preparar_datos.py` | Convierte los audios en el dataset |
| `2_entrenar.py` | Define y entrena la CNN, guarda gráficas y métricas |
| `3_evaluar.py` | Prueba externa con personas nuevas |
| `4_exportar_web.py` | Exporta los pesos de Keras a JSON para la página |
| `app_verificar.py` | Versión de escritorio (WhatsApp Desktop en la PC) |
| `figura_fourier.py` | Figura de voz real vs. clon (tiempo, espectro y log-mel) |
| `modelo/` | `mi_modelo.keras` (modelo A, el de la página) y `modelo_voz.keras` (validación cruzada) |
| `lecciones/` | Las lecciones con las que rehice el proyecto paso a paso |
| `resultados/` | Curvas, matriz de confusión, métricas y figura de Fourier |
| `docs/` | Paper (formato Revista 3i) y presentación |

## Correrlo en la PC

```
py -3.14 -m pip install -r requirements.txt
py -3.14 app_verificar.py --modelo modelo/mi_modelo.keras
```

Para volver a entrenar se necesitan los audios, que no están en el repo (ver abajo).

## Ética

Todas las personas dieron su consentimiento para grabar y clonar su voz con fines académicos.
Por eso **no se suben los audios** ni los clones, y en el paper aparecen con códigos (P1 a P6, E1 a E3).
Los clones se hicieron con XTTS-v2.

**Autor:** Luis Marcelo Aguilera Salazar · Universidad Católica Boliviana San Pablo · 2026
