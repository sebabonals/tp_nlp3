---
id: backtesting_sesgos
title: "Backtesting: sesgos y validación"
source: "Pardo, R. (2008). The Evaluation and Optimization of Trading Strategies"
date: 2008-01-01
type: metodologia
---
Un backtest simula una estrategia sobre datos históricos, pero sus resultados se inflan con facilidad. El sesgo de anticipación (look-ahead bias) aparece cuando la simulación usa información que no estaba disponible en el momento de la decisión, por ejemplo calcular señales con el cierre de una vela que todavía no terminó. Por eso las señales deben calcularse solo con velas cerradas.

El sobreajuste (overfitting) ocurre cuando se optimizan muchos parámetros hasta que la estrategia describe el ruido del pasado en lugar de un patrón repetible. Un resultado excelente con muchos parámetros y pocas operaciones es una señal de alerta, no de éxito. El análisis walk-forward, propuesto por Robert Pardo, optimiza en una ventana de datos, prueba en la ventana siguiente fuera de muestra y repite el proceso avanzando en el tiempo.

Otros errores frecuentes son ignorar los costos (comisiones, slippage y funding en derivados), usar una muestra con muy pocas operaciones y evaluar solo en un régimen de mercado, por ejemplo solo en una fase alcista. Una estrategia con relación riesgo/beneficio de 2 necesita más de un 33% de aciertos para cubrir pérdidas antes de costos; sobre datos aleatorios, un resultado cercano a ese punto de equilibrio es lo esperable.

Como referencia, conviene comparar la estrategia contra una línea base simple (por ejemplo, comprar y mantener) y reportar la cantidad de operaciones, el porcentaje de aciertos, el R promedio por operación y la caída máxima del capital.
