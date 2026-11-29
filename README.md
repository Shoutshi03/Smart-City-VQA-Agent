---
title: Urban-VQA Agent
emoji: 🏙️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.0.1
app_file: app.py
python_version: 3.10
pinned: false
---

# Smart-City-VQA-Agent

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

> **A Vision-Language Assistant combining SigLIP visual embeddings, FAISS vector memory, and Google Gemini multimodal reasoning for safety-critical urban scene analysis.**

## Project Overview

**Smart-City-VQA-Agent** is a multimodal computer vision assistant designed for smart city infrastructures and driving assistance. By combining **SigLIP** semantic visual encoding, **FAISS** similarity search, and **Google Gemini** multimodal reasoning, the agent can:

* **Analyze intersection and street safety** by identifying pedestrians, vehicles, and potential hazards.
* **Assist parking and maneuvering decisions** through real-time visual reasoning.
* **Leverage visual memory (RAG)** by retrieving similar historical scenes from FAISS and passing both their metadata and visual references to Gemini.
* **Stream responses in real time** through an interactive **Gradio** web interface.

## Architecture

```mermaid
graph TB
    classDef storage fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef model fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef process fill:#fff3e0,stroke:#e65100,stroke-width:2px;

    subgraph Indexing_Phase ["Indexing Phase - src/indexer.py"]
        A["Urban Images (data/sample_images/)"] --> B("SigLIP Encoder")
        B --> C{"Compute Embeddings"}
        C --> D[("data/faiss_index.bin")]
        C --> E[("data/metadata.json")]
    end

    subgraph Inference_Phase ["Inference Phase - app.py & src/agent.py"]
        F["Current Camera View"] --> G("SigLIP Encoder")
        G --> H["Query Vector (float32)"]
        H -->|"L2 Similarity Search"| D
        D -->|"Top-k Similar Scenes"| I["Historical Context & Images"]
        I --> J["Multimodal Prompt"]
        K["User Question"] --> J
        F --> J
        J --> L("Google Gemini (Streaming + Fallback)")
        L --> M["Safety Analysis & Retrieved Gallery"]
    end

    class D,E storage;
    class B,G,L model;
    class J process;
```

## Core Technologies

| Technology | Role |
| :--- | :--- |
| **Google Gemini (`google-genai`)** | Multimodal LLM for streaming visual reasoning and VQA (with automatic retry & fallback model). |
| **SigLIP (`google/siglip-base-patch16-224`)** | Semantic visual encoding via `sentence-transformers`. |
| **FAISS (`faiss-cpu`)** | Fast L2 similarity search for historical scene retrieval. |
| **Gradio** | Interactive web interface with streaming output, retrieved-context gallery, and sample scenes. |

## Project Structure

```text
Smart-City-VQA-Agent/
├── app.py                  # Gradio web interface
├── src/
│   ├── __init__.py
│   ├── agent.py            # SmartCityAgent (SigLIP + FAISS + Gemini)
│   └── indexer.py          # FAISS index & JSON metadata builder
├── data/
│   └── sample_images/      # Urban sample scenes (and optional annotations.json)
├── tests/
│   └── test_agent.py       # Unit tests with mocked models/API
├── .env.example            # Environment variables template
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Quick Start

### Prerequisites

- Python **3.10+**
- A **Google Gemini API Key**

### Installation

```bash
git clone https://github.com/Shoutshi03/SmartCity-VQA-Agent.git
cd SmartCity-VQA-Agent
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

### Build the Visual Memory Index

Place urban scene images in `data/sample_images/` (optionally with an `annotations.json` mapping filenames to descriptions/tags), then run:

```bash
python -m src.indexer
```

This generates `data/faiss_index.bin` and `data/metadata.json`.

### Run Locally

```bash
python app.py
```

Open `http://127.0.0.1:7860` in your browser.

## Test Scenarios

| Scenario | Suggested Query | Expected Outcome |
| :--- | :--- | :--- |
| **Parking Search** | "Is it safe to park or maneuver here? Explain why." | Identification of available spots, obstacles, and clearance. |
| **Safety Analysis** | "What are the potential safety risks or pedestrian hazards in this scene?" | Detection of pedestrians, traffic signals, or road hazards. |
| **Traffic Flow** | "Describe the traffic flow and any obstacles to watch out for." | Actionable observations based on current and historical scenes. |

## Running Tests

```bash
pytest -v
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request or open an Issue.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
