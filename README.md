# 🚚 OptiCaos: Optimizador de Caos

Simulador de **logística urbana estocástica**: repartidores que entregan pedidos en una ciudad con tráfico cambiante, recalculando sus rutas en tiempo real.

![Simulación en marcha con mapa, métricas y gráficas](docs/screenshot.png)

## Modelos que combina

| Elemento | Técnica |
|---|---|
| Tráfico urbano | **Cadenas de Markov** (4 estados) |
| Llegada de pedidos | **Proceso de Poisson** (λ configurable) |
| Accidentes | **Bernoulli** (p = 0.04 por paso) |
| Optimización de rutas | **Colonia de hormigas (ACO)**, se recalcula en cada evento |
| Asignación de pedidos | Heurística del repartidor más cercano |

## Tecnologías

Python · FastAPI · WebSocket · NumPy · NetworkX · SciPy · Streamlit · Plotly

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

**Versión Streamlit:**
```bash
streamlit run app.py
```

## Parámetros de la simulación

Tamaño de la cuadrícula, número de repartidores, λ de pedidos y semilla aleatoria.

## Estructura

```
city.py         # Grafo de la ciudad y matriz de transición del tráfico
aco.py          # Algoritmo de colonia de hormigas
simulation.py   # Motor de simulación
main.py         # Backend FastAPI + WebSocket
app.py          # Interfaz alterna en Streamlit
static/         # Frontend web
```
