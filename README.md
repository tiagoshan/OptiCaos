# 🚚 OptiCaos: Optimizador de Caos

Simulador de **logística urbana estocástica**: repartidores que entregan pedidos en una ciudad con tráfico cambiante, recalculando sus rutas en tiempo real.

![Centro de control con el mapa animado, las métricas y el registro de actividad](docs/screenshot.png)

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

Python · FastAPI · WebSocket · NumPy · NetworkX · Streamlit · Plotly

## Cómo ejecutarlo

```bash
git clone https://github.com/tiagoshan/OptiCaos.git
cd OptiCaos
pip install -r requirements.txt
```

**Versión web (FastAPI + WebSocket):**
```bash
uvicorn main:app --reload
```

En el mapa se ven los repartidores moviéndose por las calles, sus rutas, los pedidos, las entregas y los accidentes. El panel lateral agrupa actividad, ajustes, gráficas y modelo, y las animaciones se desactivan si el sistema pide movimiento reducido.

**Versión Streamlit:**
```bash
streamlit run app.py
```

## Parámetros de la simulación

Tamaño de la cuadrícula, número de repartidores, λ de pedidos y semilla aleatoria.

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest
```

## Estructura

```
city.py         # Grafo de la ciudad y matriz de transición del tráfico
aco.py          # Algoritmo de colonia de hormigas
simulation.py   # Motor de simulación
main.py         # Backend FastAPI + WebSocket
app.py          # Interfaz alterna en Streamlit
static/         # Frontend web
tests/          # Pruebas de la simulación y del ACO
```
