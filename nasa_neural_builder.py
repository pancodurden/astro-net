import requests
import json
import numpy as np
from tqdm import tqdm
import networkx as nx

# Ollama Configuration
OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "nomic-embed-text"

# NASA Exoplanet Archive API Endpoint
NASA_API_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,discoverymethod,disc_year,pl_orbper,st_spectype+from+ps+where+default_flag=1&format=json"

print("Connecting to NASA Exoplanet Archive...")

try:
    response = requests.get(NASA_API_URL, timeout=45)
    nasa_data = response.json()
except Exception as e:
    print(f"Connection failed: {e}")
    exit()

print(f"Successfully retrieved {len(nasa_data)} confirmed exoplanets.")

nodes = []
summaries = []

def get_star_group(spectype):
    """Extracts the spectral class from the star type string."""
    if not spectype: return "Unknown"
    return str(spectype)[0].upper()

print("Processing dataset...")
for i, row in enumerate(nasa_data):
    pl_name = str(row.get('pl_name', 'Unknown'))
    unique_id = f"{pl_name}_{i}" 
    hostname = row.get('hostname', 'Unknown')
    method = row.get('discoverymethod', 'Unknown')
    st_type = row.get('st_spectype', '')
    discovery_year = row.get('disc_year', 2026)

    # Descriptive summary for semantic embedding
    summary = f"Planet {pl_name} orbits star {hostname} of type {st_type}. Discovered in {discovery_year} using {method}."
    summaries.append(summary)
    
    nodes.append({
        "id": unique_id,
        "name": pl_name,
        "hostname": hostname,
        "group": get_star_group(st_type),
        "year": discovery_year,
        "val": 1.5, # Node size configuration
    })

print(f"Vectorizing {len(nasa_data)} planets via Ollama (Batch Mode)...")
embeddings = []
BATCH_SIZE = 100 
for i in tqdm(range(0, len(summaries), BATCH_SIZE), desc="Embedding Progress"):
    batch = summaries[i:i + BATCH_SIZE]
    payload = {"model": MODEL_NAME, "input": batch}
    res = requests.post(OLLAMA_URL, json=payload)
    embeddings.extend(res.json().get('embeddings', []))

print("Computing similarity matrix (Vector Math)...")
emb_matrix = np.array(embeddings)
norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
norms[norms == 0] = 1 
emb_matrix_norm = emb_matrix / norms
sim_matrix = np.dot(emb_matrix_norm, emb_matrix_norm.T)
sim_matrix = np.triu(sim_matrix, k=1)

# Similarity Threshold (92%)
SIMILARITY_THRESHOLD = 0.92 
sources, targets = np.where(sim_matrix > SIMILARITY_THRESHOLD)

# Build NetworkX Graph for static coordinate calculation
G = nx.Graph()
for i, node in enumerate(nodes):
    G.add_node(node["id"])

links = []
for s, t in zip(sources, targets):
    sim = float(sim_matrix[s, t])
    links.append({
        "source": nodes[s]["id"],
        "target": nodes[t]["id"],
        "value": sim
    })
    G.add_edge(nodes[s]["id"], nodes[t]["id"], weight=sim)

print("Calculating 3D static coordinates (Freezing the layout)...")

# Force-directed layout for 3D stabilization
pos = nx.spring_layout(G, dim=3, iterations=150, weight='weight', scale=1000)

print("Finalizing spatial data points...")

# Injecting fixed coordinates into node data
for node in nodes:
    node['x'] = float(pos[node['id']][0])
    node['y'] = float(pos[node['id']][1])
    node['z'] = float(pos[node['id']][2])
    # Setting fixed coordinates (fx, fy, fz) to disable dynamic simulation on client-side
    node['fx'] = node['x']
    node['fy'] = node['y']
    node['fz'] = node['z']

graph_data = {"nodes": nodes, "links": links}
with open("astro_graph_data.json", "w", encoding="utf-8") as f:
    json.dump(graph_data, f, indent=4)

print(f"Phase 2 Complete! {len(nodes)} Nodes and {len(links)} Fixed Synapses exported to JSON.")