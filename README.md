# Clasificación de paisajes con Deep Learning: MLP vs CNN
**TLY1102 · Técnicas Avanzadas de Machine Learning · EP3 · Sección 001D**
Christian Pastran · Alessandro Rosell · Diego Mancilla
Este informe acompaña al notebook [`notebooks/EP3_Pipeline_MLP_vs_CNN.ipynb`](notebooks/EP3_Pipeline_MLP_vs_CNN.ipynb). El notebook hace todo
lo que se describe aquí, de principio a fin, y guarda las tablas en `results/` y los gráficos en `images/`. Cualquiera que lo ejecute debería
obtener los mismos resultados.
---
## 1. El problema
Una empresa que trabaja con imágenes de drones y satélites las clasifica a mano en 6 tipos de paisaje: edificios (`buildings`), bosque (`forest
`), glaciar (`glacier`), montaña (`mountain`), mar (`sea`) y calle (`street`). Hacerlo a mano es lento, caro y se cometen errores. Esas
etiquetas se usan después en catálogos y buscadores, así que un error termina afectando a quien busca las imágenes.
Queremos saber si un modelo de Deep Learning puede hacer gran parte de ese trabajo de forma automática y confiable.
## 2. Objetivos
**Objetivo general:** armar un pipeline que entrene, mejore, revise y compare dos modelos (una MLP y una CNN) y que permita elegir, con
evidencia, cuál conviene usar.
**Objetivos específicos:**
1. Unir en un solo flujo todas las etapas: carga de datos, análisis exploratorio, preprocesamiento, construcción de modelos, entrenamiento,
regularización, evaluación, auditoría y optimización.
2. Medir cuánto aporta cada técnica de regularización: Early Stopping, Dropout, L2, Batch Normalization y Data Augmentation.
3. Ajustar los hiperparámetros cambiando uno a la vez, dándole a los dos modelos las mismas oportunidades.
4. Revisar los modelos con varias métricas, con herramientas de explicabilidad (Grad-CAM y LIME) y buscando posibles sesgos.
## 3. Metas (KPIs) y resultados
| KPI | Meta | MLP | CNN |
|---|---|---|---|
| Recall macro (test) | ≥ 0.85 | 0.597 ✗ | 0.830 ✗ |
| Precision macro (test) | ≥ 0.80 | 0.596 ✗ | 0.839 ✓ |
| F1 macro (test) | ≥ 0.82 | 0.595 ✗ | 0.831 ✓ |
| Imágenes que el modelo etiqueta solo con 95 % de acierto | ≥ 80 % | 11.1 % ✗ | 54.9 % ✗ |
La última fila traduce la meta del negocio, *"reducir en 80 % el etiquetado manual"*, a algo que se puede medir. El modelo solo etiqueta las
imágenes en las que está muy seguro, y en ese grupo acierta al menos el 95 % de las veces. Las demás pasan a revisión de una persona.
## 4. Los datos
Usamos el dataset **Intel Image Classification** de Kaggle (`puneet6060/intel-image-classification`). Son unas 25 000 fotos en color de
150×150 píxeles, repartidas en 6 clases:
- `seg_train`: unas 14 034 imágenes con etiqueta, entre 2 191 y 2 512 por clase.
- `seg_test`: 3 000 imágenes con etiqueta. Es nuestro **test final**: no lo usamos hasta la evaluación.
- `seg_pred`: 7 301 imágenes sin etiqueta. No las usamos.
El notebook busca los datos solo, en este orden: carpeta local, archivo ZIP (local o en Drive), carpeta en Drive y, si no los encuentra, los
descarga con `kagglehub`.
## 5. Análisis exploratorio y preparación de los datos
Antes de entrenar revisamos los datos:
| Qué revisamos | Por qué |
|---|---|
| Cuántas imágenes hay por clase (train y test) | Para ver si alguna clase tiene muchas más imágenes que otra. La diferencia es pequeña: la
clase más grande tiene un 15 % más que la más chica. |
| Tamaño y modo de color de cada imagen | Algunas imágenes no miden 150×150, así que todas se redimensionan. |
| Huella MD5 de cada archivo | Para encontrar imágenes repetidas, imágenes que aparecen en train y también en test (fuga de información) y
repetidas con etiquetas distintas. |
| Color y brillo promedio por clase | Para ver si el modelo podría "hacer trampa" mirando solo el color (bosque = verde, mar = azul) en vez de
la forma. |
**Cómo preparamos los datos:**
- Dejamos como máximo 2000 imágenes por clase en train, para que todas las clases pesen lo mismo (semilla 42).
- Separamos train en 80 % para entrenar y 20 % para validar. El test no se toca.
- Reducimos las imágenes a 64×64, igual que en la EP1 y la EP2.
- La normalización (`Rescaling(1/255)`) y el aumento de datos (voltear, rotar, hacer zoom y cambiar el contraste) van **dentro del modelo**.
- Usamos `cache()` y `prefetch()` para que la carga de imágenes no frene el entrenamiento. En la EP1 este problema nos obligó a cortar el
entrenamiento antes de tiempo.
## 6. Metodología: CRISP-DM
Seguimos las fases de CRISP-DM:
| Fase | Qué hicimos | Sección del notebook |
|---|---|---|
| Entender el negocio | Problema, objetivos y KPIs | 1 |
| Entender los datos | Carga, análisis exploratorio y calidad | 4–5 |
| Preparar los datos | Balanceo, división, redimensión, normalización y aumento | 6 |
| Modelar | MLP y CNN configurables, prueba de regularización y búsqueda de hiperparámetros | 7–10 |
| Evaluar | Métricas en test, curvas ROC, matriz de confusión, cobertura, sesgos, XAI y prueba con varias semillas | 11–15 |
| Desplegar (propuesta) | Modelo recomendado con umbral de confianza y revisión humana | 15–16 |
### Cómo funciona el pipeline
```
obtener_dataset → EDA/calidad → crear_variante → cargar_datasets
 → construir_mlp(cfg) | construir_cnn(cfg) (misma entrada: [aumento] → Rescaling)
 → entrenar(cfg) [mismas épocas, paciencia, semilla → REGISTRO]
 → ablación (A0…A5) → búsqueda OFAT → mejor configuración por val_acc
 → evaluación en test → auditoría de sesgos → XAI → robustez → comparación y selección
```
Cada etapa es una función. La salida de una es la entrada de la siguiente. La MLP y la CNN pasan por exactamente las mismas etapas; lo único
que cambia es la función que construye el modelo.
### Una comparación justa
Para que la comparación entre MLP y CNN sea pareja, los dos modelos tienen:
- Los mismos datos, la misma división, la misma resolución y la misma semilla.
- El mismo máximo de épocas (30) y la misma paciencia de Early Stopping (5).
- El mismo optimizador (Adam).
- Las mismas pruebas de regularización.
- El mismo número de pruebas de hiperparámetros: 3 hiperparámetros (learning rate, dropout y tamaño del modelo) con 3 valores cada uno.
La mejor configuración se elige solo con los datos de validación. El test se usa una sola vez, al final.
## 7. Resultados
**Recomendamos la CNN**, junto con un umbral de confianza: las imágenes en las que el modelo duda pasan a revisión humana.
| | MLP | CNN |
|---|---|---|
| Accuracy en test | 0.598 | 0.831 |
| F1 macro en test | 0.595 | 0.831 |
| ROC-AUC | 0.881 | 0.975 |
| F1 con 3 semillas (media ± desviación estándar) | 0.579 ± 0.014 | 0.804 ± 0.034 |
| Diferencia entre train y validación | 0.150 | 0.052 |
| Parámetros | 3.21 millones | 1.14 millones |
| Segundos por época | 1.2 | 5.2 |
La CNN es mejor en casi todo: acierta más, se sobreajusta menos, tiene casi 3 veces menos parámetros y se puede explicar con Grad-CAM. La MLP
solo gana en velocidad de entrenamiento. Aun así, la CNN no alcanza la meta de recall (0.830 frente a 0.85) ni la de cobertura (54.9 % frente
a 80 %). Por eso proponemos usar transfer learning en la siguiente versión.
Los archivos con todos los resultados se crean al ejecutar el notebook:
| Archivo | Qué tiene |
|---|---|
| `results/registro_experimentos.csv` | Todos los entrenamientos: configuración, accuracy en train y validación, diferencia entre ambos,
épocas, tiempo y parámetros. |
| `results/comparacion_final.csv` | MLP vs CNN en test: Accuracy, Precision, Recall, F1, ROC-AUC, cobertura, tiempos y parámetros. |
| `results/metricas_test_std.csv` | Las métricas en test con su desviación estándar, calculada con bootstrap (1000 remuestreos del test). |
| `results/robustez_semillas.csv` | Las métricas en test entrenando con 3 semillas distintas. |
| `images/*.png` | Todos los gráficos usados en la presentación. |
## 8. Auditoría, sesgos y ética
- **Qué sesgos buscamos:**
 - Si el modelo acierta mucho más en unas clases que en otras.
 - Si acierta distinto en imágenes claras y oscuras.
 - Errores en los que el modelo estaba muy seguro (pueden ser imágenes mal etiquetadas o ambiguas).
 - Imágenes repetidas entre train y test.
 - Si el modelo se guía solo por el color.
- **Explicabilidad (XAI):**
 - Grad-CAM en la última capa convolucional de la CNN: muestra en qué parte de la imagen se fijó el modelo.
 - LIME en los dos modelos, con las mismas imágenes, para comparar qué mira cada uno.
 - Los pesos de la primera capa de la MLP vistos como imágenes.
- **Aspectos éticos:**
 - Siempre debe haber una persona revisando los casos dudosos, gracias al umbral de confianza.
 - El dataset no dice de qué lugares son las fotos, así que el modelo podría funcionar peor en otras regiones.
 - Un modelo así también podría usarse para vigilancia.
 - Las explicaciones visuales permiten revisar por qué el modelo puso cada etiqueta.
## 9. Limitaciones y qué haríamos después
- Usamos imágenes de 64×64. Lo siguiente sería transfer learning (EfficientNetB0 o MobileNetV2) con imágenes de 224×224.
- Cambiar un hiperparámetro a la vez no muestra cómo se afectan entre ellos. Lo siguiente sería una búsqueda bayesiana (Optuna o KerasTuner).
- Usamos una sola división de validación. Lo siguiente sería validación cruzada k-fold.
- Las probabilidades del modelo no están calibradas. Antes de fijar el umbral en producción habría que calibrarlas, por ejemplo con *
temperature scaling*.
## 10. Estructura del proyecto
```
proyecto_EP3/
├── README.md ← este informe
├── notebooks/
│ └── EP3_Pipeline_MLP_vs_CNN.ipynb
├── data/ ← datos (en Colab se usa /content/data, en disco local)
├── models/ ← mejor_mlp.keras, mejor_cnn.keras
├── images/ ← gráficos generados
└── results/ ← tablas CSV generadas
```
## 11. Cómo ejecutarlo
1. Subir la carpeta `proyecto_EP3/` a `MyDrive/tecnicasAvanzadas/` y abrir el notebook en Google Colab.
2. Activar la GPU: **Entorno de ejecución → Cambiar tipo de entorno → T4 GPU**.
3. Dejar el dataset en alguna de estas ubicaciones. Si no está, el notebook lo descarga solo con `kagglehub`.
 - `MyDrive/tecnicasAvanzadas/Intel_Image_Classification.zip`
 - `MyDrive/tecnicasAvanzadas/Intel Image Classification/`
4. Ir a **Entorno de ejecución → Ejecutar todas**. Para una prueba rápida, poner `MODO_RAPIDO = True`. Con GPU, todo tarda entre 30 y 45
minutos aproximadamente.
Se necesita: TensorFlow 2.16 o superior (Keras 3), scikit-learn, pandas, seaborn, Pillow, scikit-image y `lime` (se instala en la primera
celda).
## Declaración de uso de Inteligencia Artificial
En este proyecto usamos un asistente de IA generativa (Claude, de Anthropic) como apoyo:
- **Qué hizo la IA:** a partir de nuestros notebooks de la EP1 (MLP) y la EP2 (CNN), la pauta de la EP3 y la descripción del dataset, propuso
la estructura del pipeline. También escribió el código del notebook (carga, análisis exploratorio, pruebas de regularización, búsqueda de
hiperparámetros, evaluación, auditoría de sesgos y XAI) y un primer borrador de este README.
- **Qué hicimos nosotros:** los modelos MLP y CNN de base, el planteamiento del problema y los KPIs, y el análisis de la EP1 y la EP2. Además,
ejecutamos el notebook, revisamos los resultados, interpretamos las métricas y los gráficos, escribimos las conclusiones y preparamos la
defensa.
- Revisamos y ejecutamos todo lo generado con IA, y nos hacemos responsables de la versión final.
## Referencias
Están en la sección 17 del notebook: Srivastava et al. (2014), Ioffe & Szegedy (2015), Kingma & Ba (2015), Ribeiro et al. (2016), Selvaraju et
al. (2017), Shorten & Khoshgoftaar (2019), CRISP-DM (2000) y el dataset en Kaggle.
