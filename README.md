# Avaria Astro-Net

A 2D WebGL data visualization system mapping 6,000+ confirmed NASA exoplanets based on physical and orbital similarity using local LLM embeddings and Cosine Similarity.

## Overview

Avaria Astro-Net analyzes the NASA Exoplanet Archive by converting planetary parameters into high-dimensional vector embeddings. By processing these datasets through a local LLM (nomic-embed-text), the system establishes synaptic links between planets that share a similarity threshold of 92% or higher. 

The architecture utilizes a pre-calculated "frozen" coordinate system to offload complex physics simulations from the client-side browser to the backend, ensuring a stable 60+ FPS rendering experience on WebGL.

## Quick Start (Explore Simulation)

The pre-calculated spatial and synaptic data is already compiled in `astro_graph_data.json`. To launch the visualization:

1. Open a terminal in the project directory.
2. Start a local server:
   python -m http.server 8000
3. Navigate to http://localhost:8000 in your web browser.

## Tech Stack
- **Backend Pipeline:** Python 3.10+, NetworkX, NumPy
- **Frontend Engine:** HTML5, CSS3, Force-Graph (WebGL)
- **Embedding Model:** Ollama (nomic-embed-text:latest)
- **Data Source:** NASA Exoplanet Archive API

---
*Developed by Ali Suat Batmaz*