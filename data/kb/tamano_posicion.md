---
id: tamano_posicion
title: "Tamaño de posición y riesgo por operación"
source: "Tharp, V. (2008). The Definitive Guide to Position Sizing"
date: 2008-01-01
type: gestion_riesgo
---
El tamaño de la posición determina cuánto se pierde si se alcanza el stop. La regla de riesgo fijo define primero el monto a arriesgar como un porcentaje del capital y luego calcula el tamaño: tamaño = (capital × riesgo por operación) / (entrada − stop loss).

Ejemplo: con un capital de 10.000 USD y un riesgo del 1% se arriesgan 100 USD. Si la entrada es 60.000 USD y el stop está en 58.800 USD, la distancia es de 1.200 USD por BTC y el tamaño resulta 100 / 1.200 = 0,0833 BTC, una posición de unos 5.000 USD. Si el stop se aleja, el tamaño baja para mantener el mismo riesgo.

El apalancamiento no cambia la pérdida máxima si el stop se respeta, pero acerca el precio de liquidación y puede cerrar la posición antes de llegar al stop en movimientos bruscos. Por eso el tamaño debe calcularse a partir del stop y no del apalancamiento disponible.

El criterio de Kelly (Kelly, 1956) calcula la fracción óptima del capital como f = p − (1 − p) / b, donde p es la probabilidad de acierto y b la relación ganancia/pérdida. Con p = 0,40 y b = 2 se obtiene f = 0,10. En la práctica se usa una fracción de Kelly, por ejemplo la mitad, porque las estimaciones de p son inciertas y el Kelly completo produce caídas profundas del capital. Posiciones correlacionadas, como varios longs en criptoactivos al mismo tiempo, suman riesgo y deben contarse juntas.
