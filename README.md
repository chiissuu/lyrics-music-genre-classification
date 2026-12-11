# Género musical a partir de la letra con NLP

[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green)](LICENSE)
[![Kaggle](https://img.shields.io/badge/Kaggle-notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/chiissuu/proj-jesus-leon-romero-atienza)

Clasificación del género musical de una canción utilizando **solo su letra**, con procesamiento del lenguaje natural (NLP). Es el proyecto final de la asignatura de Inteligencia Artificial (curso 2026-2027), con seis géneros: Dance, Heavy Metal, Hip Hop, Indie, Pop y Rock.

Comparo siete experimentos, desde TF-IDF con regresión logística hasta el ajuste fino de DistilBERT y los embeddings preentrenados de frases. El modelo elegido, **TF-IDF de palabras y caracteres con un SVM lineal**, obtiene un **F1 macro de 0,498 en validación** y de **0,501 en test**.

Como las clases están muy desbalanceadas (Rock tiene casi el 40 % de las letras y Dance poco más del 3 %), la métrica principal es el **F1 macro**: la media del F1 de los seis géneros, donde todos pesan igual.

## Contenido

| Archivo | Qué hay |
| --- | --- |
| [`Proj_Jesus_Leon_Romero_Atienza.ipynb`](Proj_Jesus_Leon_Romero_Atienza.ipynb) | Notebook ejecutado con el código, las gráficas y la explicación de cada paso |

El notebook sigue este orden:
1. **Introducción, configuración y exploración:** 53.882 letras en inglés del dataset [`juliensimon/autonlp-data-song-lyrics`](https://huggingface.co/datasets/juliensimon/autonlp-data-song-lyrics).
2. **Limpieza:** quita etiquetas entre corchetes, marcas como «Chorus» y créditos de autores, y elimina duplicados y letras con géneros contradictorios.
3. **Separación 80/10/10** con `StratifiedGroupKFold`: las versiones casi idénticas de una canción van siempre al mismo conjunto.
4. **Experimentos E0–E6:** representación del texto, entrenamiento, matriz de confusión y conclusiones de cada uno.
5. **Comparación:** mapa de calor del F1 por género, coste frente a resultado, evaluación en test y gráfica polar.
6. **Análisis de errores:** confusiones más frecuentes y curvas ROC por género.
7. **Limitaciones, conclusiones y referencias.**

## Experimentos

| Experimento | Modelo | F1 macro validación | F1 macro test | Tiempo registrado |
| --- | --- | ---: | ---: | ---: |
| E0 | TF-IDF (palabras y parejas) y regresión logística | 0,471 | 0,474 | 69 s |
| E1 | Embeddings aprendidos y promedio (`GlobalAveragePooling1D`) | 0,380 | 0,385 | 19 s |
| E2 | CNN 1D (256 tokens) | 0,401 | 0,405 | 51 s |
| E3 | DistilBERT con ajuste fino (256 tokens) | 0,430 | 0,450 | 1.197 s |
| E4 | DistilBERT con ajuste fino (512 tokens) | 0,443 | 0,462 | 2.400 s |
| **E5** | **TF-IDF de palabras y caracteres y SVM lineal** | **0,498** | **0,501** | **197 s** |
| E6 | Embeddings de frases (`all-mpnet-base-v2`) y regresión logística | 0,398 | 0,401 | 601 s |

Elegí **E5** por tener el mejor F1 macro de validación. En test obtiene un F1 macro de 0,501 y una accuracy de 0,612. Los tiempos no miden exactamente lo mismo en todos los experimentos, así que la comparación de coste es orientativa.

Las conclusiones principales son cuatro:
- La letra permite reconocer el género **solo en parte**: Hip Hop es fácil (F1 de 0,85), mientras que Rock, Pop, Indie y Dance se confunden mucho.
- **Más complejidad no significa mejores resultados:** un modelo clásico bien ajustado gana a DistilBERT en F1 macro y tarda mucho menos.
- Leer más letra mejora a DistilBERT (E3 → E4), pero a cambio de doblar el tiempo.
- La etiqueta es el género del **artista**, no de la canción, lo que limita lo que puede aprender cualquier modelo.

## Ejecutar

Puedes ver el notebook ejecutado o copiarlo y ejecutarlo directamente en [Kaggle](https://www.kaggle.com/code/chiissuu/proj-jesus-leon-romero-atienza), con **Copy & Edit**.

El notebook está pensado para Kaggle con **GPU T4 ×2 e Internet**, que se utiliza para descargar el dataset de Hugging Face y los modelos preentrenados. Los datos **no se incluyen** en el repositorio: el notebook los descarga de una versión fija del dataset.

E3, E4 y los embeddings de E6 se ejecutan en un proceso de Python aparte (`transformer_generos.py` y `embeddings_frases.py`, que crea el propio notebook), ya que TensorFlow y PyTorch daban problemas al compartir la GPU en el mismo proceso. La ejecución completa tarda unos 90 minutos.

En local:

```bash
pip install tensorflow torch "transformers==4.57.3" datasets accelerate "sentence-transformers>=3,<6" scikit-learn pandas matplotlib joblib jupyter
jupyter notebook Proj_Jesus_Leon_Romero_Atienza.ipynb
```

Para entrenar DistilBERT en un tiempo razonable hace falta una GPU.

## Tecnologías

Python · scikit-learn · TensorFlow · Keras · PyTorch · Hugging Face Transformers · DistilBERT · Sentence-Transformers · pandas · Matplotlib · Kaggle

## Licencia

El código se distribuye bajo la licencia MIT. Consulta el archivo [LICENSE](LICENSE). Las letras de las canciones tienen derechos de autor: el notebook solo muestra fragmentos cortos con fines educativos.

## Autor

**Jesús León Romero Atienza**: [github.com/chiissuu](https://github.com/chiissuu)
