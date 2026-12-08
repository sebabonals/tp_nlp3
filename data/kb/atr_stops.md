---
id: atr_stops
title: "ATR y colocación de stops"
source: "Wilder, J. W. (1978); Kaufman, P. (2013). Trading Systems and Methods"
date: 2013-01-01
type: gestion_riesgo
---
El ATR (Average True Range) de 14 períodos mide la volatilidad promedio de cada vela. Se usa para dimensionar stops y objetivos en función de la volatilidad actual y no de un porcentaje fijo.

Un stop a 1.5×ATR por debajo de la entrada deja espacio para el ruido normal del mercado en velas de 4h. Un stop a 2×ATR es más conservador y reduce las salidas por ruido, a costa de un riesgo mayor por operación. Stops menores a 1×ATR son barridos con frecuencia.

Para el objetivo, un take profit a 3×ATR con stop a 1.5×ATR da una relación riesgo/beneficio de 2. Con stop a 1.5×ATR y objetivo a 4×ATR la relación sube a 2.67. Colocar el stop por debajo del mínimo de oscilación reciente (swing low) y no en números redondos evita zonas de liquidez evidentes.
