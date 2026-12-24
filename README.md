# 🚚 OptiCaos: Optimizador de Caos

Simulador de **logística urbana estocástica**: repartidores que entregan pedidos en una ciudad con tráfico cambiante, recalculando sus rutas en tiempo real.

![Centro de control con el mapa animado, las métricas y el registro de actividad](docs/screenshot.png)

## ¿El ACO mejora las entregas?

Comparado con ir siempre a la parada más cercana (vecino más cercano), con la misma ciudad, tráfico, accidentes y pedidos. Promedio de 30 semillas y 300 pasos; los tiempos están en pasos de simulación.

| Carga | λ · pedidos por repartidor | Entrega media: vecino → ACO | p95: vecino → ACO | A tiempo: vecino → ACO | Semillas en que gana el ACO |
|---|---|---|---|---|---|
| Baja | 0.3 · 3 | 18.3 → 17.3 (−5 %) | 40.8 → 37.2 | 69 % → 72 % | 22 de 30 |
| Media | 0.5 · 5 | 29.1 → 27.1 (−7 %) | 69.8 → 62.7 | 48 % → 49 % | 24 de 30 |
| Alta | 0.8 · 8 | 44.5 → 40.6 (−9 %) | 97.6 → 88.5 | 26 % → 29 % | 25 de 30 |

**Lo que se aprendió:**

- **Importa qué se optimiza.** Un ACO que busca el recorrido más corto no mejora las entregas: empata en carga baja y es peor en media y alta (30.1 y 47.6 de entrega media). Gana cuando minimiza lo que espera cada cliente.
- **La ventaja crece con la carga**, porque hay más órdenes posibles entre los que elegir.
- **No gana siempre:** en 5 a 8 de cada 30 semillas el vecino más cercano termina mejor. El ACO ordena las paradas que conoce en ese momento, sin prever los pedidos que llegarán.
- **Tiene un costo:** calcular una ruta toma unas 4 veces más (unos 31 ms frente a 7 ms en carga alta, en un equipo de escritorio).

Para repetirlo:

```bash
python benchmark.py
```

## Modelos que combina

| Elemento | Técnica |
|---|---|
| Tráfico urbano | **Cadenas de Markov** (4 estados) |
| Llegada de pedidos | **Proceso de Poisson** (λ configurable) |
| Accidentes | **Bernoulli** (p = 0.04 por paso) |
| Orden de las paradas | **Colonia de hormigas (ACO)**, siempre recoge antes de entregar |
| Camino entre paradas | **Dijkstra** sobre el tráfico actual |
| Asignación de pedidos | Heurística del repartidor más cercano |

## Cómo se mueven los repartidores

- En cada paso avanzan 1.5 unidades de tiempo de viaje, así que una calle congestionada o bloqueada tarda más en cruzarse (bloqueada: 10 veces más que libre).
- La ruta se recalcula al asignar un pedido, al ocurrir un accidente o cuando el tráfico la vuelve un 25 % más lenta.
- Un repartidor que va a mitad de una calle la termina antes de cambiar de rumbo.
- Con la misma semilla y los mismos parámetros, la simulación da el mismo resultado.

## Tecnologías

Python · FastAPI · WebSocket · NumPy · NetworkX · JavaScript (canvas) · Chart.js

## Cómo ejecutarlo

```bash
git clone https://github.com/tiagoshan/OptiCaos.git
cd OptiCaos
pip install -r requirements.txt
```

```bash
uvicorn main:app --reload
```

Abre http://127.0.0.1:8000. La pestaña **Comparar** (`/comparar`) corre el ACO y el vecino más cercano lado a lado, con la misma ciudad, tráfico, accidentes y pedidos. Cada visitante tiene sus propias simulaciones en las dos pestañas.

![Dos mapas lado a lado con el marcador de cada estrategia](docs/comparar.png)

En el mapa se ven los repartidores moviéndose por las calles, sus rutas, los pedidos, las entregas y los accidentes. El panel lateral agrupa actividad, ajustes, gráficas y modelo, y las animaciones se desactivan si el sistema pide movimiento reducido.

## Publicar una demo

El repositorio incluye `render.yaml` para [Render](https://render.com): en **New > Blueprint** se elige el repositorio y queda configurado. El servidor admite 30 pestañas abiertas a la vez (`MAX_SESSIONS` en `main.py`).

## Parámetros de la simulación

Tamaño de la cuadrícula, número de repartidores, λ de pedidos, semilla aleatoria y, en la versión web, estrategia de ruta (ACO o vecino más cercano) y pedidos por repartidor.

El botón **Calles usadas** resalta las calles por las que más han pasado las rutas elegidas recientemente.

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest
```

## Estructura

```
city.py         # Grafo de la ciudad y matriz de transición del tráfico
aco.py          # Estrategias de ruta: colonia de hormigas y vecino más cercano
benchmark.py    # Comparación de estrategias con las mismas condiciones
simulation.py   # Motor de simulación
main.py         # Backend FastAPI + WebSocket
static/         # Frontend web: simulación y comparación
tests/          # Pruebas de la simulación, el ACO y el servidor
```

## Licencia

[MIT](LICENSE).
