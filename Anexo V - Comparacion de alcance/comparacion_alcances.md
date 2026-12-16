# Comparación de alcances entre usar sólo La Plata o usar 3 ciudades

Documenta por qué el trabajo, que empezó sobre La Plata, Berisso y Ensenada,
terminó enfocado en La Plata, y muestra los resultados de las dos versiones lado a lado.

## 1. De dónde sale

El plan incial delimitaba la región como los partidos de La Plata, Berisso y Ensenada. Al revisar los avances, la
cátedra observó que dos de las tres ciudades tenían muy pocos registros y sugirió trabajar solo con La Plata. Antes de
cambiar el alcance se midió qué efecto tenía, para que la decisión se apoyara en datos y no solo en la sugerencia.

El corpus de modelado tiene 8.721 avisos: 8.157 de La Plata (93,5%), 397 de Berisso y 167 de Ensenada. En el conjunto
de prueba quedan 1.635, 81 y 35.

## 2. Qué se comparó

Las dos versiones usan el mismo código, el mismo modelo (promedio de 5 árboles XGBoost con las mismas variables e
hiperparámetros) y el mismo protocolo de evaluación. Cambia solo qué avisos entran:

| | Versión La Plata (la del informe) | Versión tres ciudades |
|---|---|---|
| Avisos que entran al modelo | 8.157 | 8.721 |
| Conjunto de prueba (partición oficial) | 1.633 | 1.751 |


## 3. Resultados

Los dos conjuntos de prueba no son los mismos avisos (cada versión arma su partición), así que esta tabla compara
niveles, no aviso por aviso. La comparación emparejada está en el punto 4.

| Medida | La Plata | Tres ciudades | Lectura |
|---|---|---|---|
| Retención del embudo | 86,0% | 82,3% (Berisso 57%, Ensenada 40%) | El recorte sesga menos en La Plata |
| Campeón sin fotos, partición oficial | 12,99% | 12,31% | Distinto conjunto de prueba: no se comparan |
| Modelo con fotos, partición oficial | **11,67%** | 11,87% | |
| Escalera, 4 particiones (mercado · lineal · tabular · +geo · +zonal · +fotos) | 24,76 · 21,21 · 17,29 · 13,38 · 13,24 · **11,93 ±0,17** | 25,12 · 21,00 · 17,05 · 13,33 · 13,04 · **11,86 ±0,29** | Prácticamente iguales; La Plata varía menos entre particiones |
| Aporte de la geografía (Δ por partición) | −4,5 · −3,6 · −3,6 · −4,1 pp | −3,5 · −3,0 · −3,2 · −5,1 pp | Corroborada en las dos |
| Aporte de las fotos (Δ por partición) | −0,9 · −1,7 · −1,2 · −1,4 pp | −0,5 · −1,6 · −1,2 · −1,4 pp | |
| Intervalo del 95% de las fotos | **excluye el 0 en las 4** | cruza el 0 en 1 de 4 | Corroborada en La Plata; con reserva en las tres |
| Nivel zonal | sin aporte demostrable | sin aporte demostrable | Igual |
| Cobertura del rango (objetivo 60%) | 61,7%, ancho 35,3% | 58,5%, ancho 32,4% | Las dos dentro de lo declarado |
| Error mediano en dólares / R² en dólares | 10.248 USD / 0,77 | 10.212 USD / 0,81 | |
| Por tipo (Casa · Departamento · PH) | 16,0 · 9,6 · 12,3 | 15,2 · 9,6 · 11,7 | Casa sigue siendo el punto débil |
| Quintil más caro: error con signo | −11,0% (72% subestimadas) | −9,5% (70%) | El modelo tira al medio en las dos |
| Desvío fuera de muestra (banda neutra) | 13,24% → 26 / 50 / 24 | 13,29% → 26 / 51 / 23 | Iguales |
| Reservados contra en venta | 171 contra 648: −1,5% contra +2,4%, **−3,9 pp, p = 0,0012** | 190 contra 670: 0,0% contra +1,9%, −1,9 pp, p = 0,036 | Más claro en La Plata (ver punto 4) |

## 4. Lo que se probó para decidir

| Pregunta | Cómo se midió | Resultado |
|---|---|---|
| ¿Berisso y Ensenada mueven la métrica global? | Modelo de las tres ciudades, error por ciudad con intervalo bootstrap (`scripts/medir_solo_la_plata.py`) | El global queda 0,05 a 0,46 pp por encima del de La Plata |
| ¿Se pueden evaluar Berisso y Ensenada? | Lo mismo | Berisso da 14,0 a 18,9% en las 4 particiones: el modelo es peor ahí. Ensenada da entre 10,1 y 19,4%, con intervalos de hasta 6 a 26%: con 35 avisos de prueba no se puede afirmar nada |
| ¿Le quitan precisión al modelo de La Plata? | Mismos avisos de prueba de La Plata; un modelo entrenado con las tres ciudades contra uno entrenado solo con La Plata | Δ +0,55 · +0,01 · −0,03 · −0,12 pp; el intervalo cruza el 0 en las 4. No cambia nada |
| ¿La hipótesis depende de ellas? | Modelo de las tres ciudades, prueba restringida a los avisos de La Plata | No: geografía y fotos aportan con el intervalo excluyendo el 0 en las 4 |
| ¿Por qué los reservados dan más claro en La Plata? | Modelo de las tres ciudades restringido a los reservados de La Plata | −1,9 pp, p = 0,020. Con el modelo de La Plata, −3,9 pp, p = 0,0012. La mejora viene sobre todo del modelo, no solo de la muestra |


## 5. Decisión

- **El informe se enfoca en La Plata.** Es donde hay datos para evaluar, y la hipótesis queda corroborada sin reserva
  en las dos capas.
- **Berisso y Ensenada se declaran sin evaluación concluyente.** Los motivos medidos son pocos avisos de prueba, una
  retención del embudo de 57% y 40% (al 46% de Ensenada solo se lo pudo ubicar en el centro de la ciudad) e intervalos
  de 10 a 20 puntos de ancho.
- **El portal sigue con las tres ciudades.** Entrenar con o sin ellas da el mismo error en La Plata, y el portal
  atiende a las tres.