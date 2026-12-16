# Anexo del Trabajo Final - Sistema de tasación y recomendación inmobiliaria

Kevin Villabona - Licenciatura en Ciencia de Datos - Universidad del Gran Rosario.

Materiales complementarios del informe. Los datos son avisos de venta de
13 portales de La Plata, Berisso y Ensenada, recolectados entre Junio y Octubre de 2026.

- **Anexo I - Obtención de datos.** El cuaderno 02 reproduce la extracción con tres fichas reales. Están también
  la instrucción que recibe el modelo de lenguaje, el esquema de campos que valida su respuesta y las dos
  auditorías del informe.
- **Anexo II - Cuadernos de trabajo.** Preparación, análisis exploratorio, variables geográficas, fotos,
  entrenamiento y desvío de precios, ya ejecutados. `la_plata/` es la versión del informe y `tres_ciudades/` la
  regional.
- **Anexo III - Evaluaciones.** Cada script de `scripts/` genera el resultado de su mismo nombre en `resultados/`:
  la comparación de modelos, las fotos, las variables, los hiperparámetros, la hipótesis y los avisos reservados.
  `numeros_la_plata.json` reúne todos los números que cita el informe.
- **Anexo IV - Datos y diccionario.**
  - `corpus_avisos.csv`: los 16.107 avisos recolectados.
  - `modelado.csv`: los 8.721 que cumplen los criterios de inclusión. Los marcados con `en_la_plata = 1` son las
    8.157 viviendas del informe. También trae el grupo de partición y qué avisos quedaron en prueba en cada una de
    las 4 particiones.
  - `fotos_clip_promedio.npy`: el vector promedio de las fotos de cada aviso, en el mismo orden.
  - `diccionario_columnas.csv`: qué es cada columna. `diccionario_de_variables_del_modelo.md` explica por qué
    entra cada variable al modelo.
  - `propiedades_ejemplo/`: tres avisos de La Plata con sus fotos y la estimación del sistema, uno publicado por
    encima de lo estimado, uno en línea y uno por debajo.
- **Anexo V - Comparación de alcance.** Por qué el informe se centra en La Plata.

Versiones: Python 3.14, XGBoost 3.2, scikit-learn 1.8, pandas 3.0, PyTorch 2.6, open_clip 3.3, timm 1.0 y
Ollama 0.40 con Qwen2.5 7B. La configuración de cada modelo está en los resultados del Anexo III.
