import os
from collections.abc import Iterator
from pathlib import Path

import gradio as gr
from PIL import Image

from src.agent import SmartCityAgent

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "data" / "sample_images"

_agent: SmartCityAgent | None = None


def get_agent() -> SmartCityAgent:
    """Lazily initialize and cache the SmartCityAgent instance."""
    global _agent
    if _agent is None:
        _agent = SmartCityAgent()
    return _agent


def predict(image: Image.Image | None, question: str) -> Iterator[tuple[str, list[tuple[str, str]]]]:
    """Stream multimodal VQA reasoning and return retrieved historical scenes."""
    if image is None or not question or not question.strip():
        yield "Please upload an urban scene and enter a question.", []
        return

    try:
        agent = get_agent()
        for partial_text, gallery_items, used_model in agent.stream_vqa_response(image, question):
            yield f"[Model: {used_model}]\n\n{partial_text}", gallery_items
    except Exception as exc:
        yield f"Agent Error: {exc}", []


def _build_examples() -> list[list[str]]:
    if not SAMPLE_DIR.exists():
        return []
    sample_files = sorted(
        p for p in SAMPLE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    prompts = [
        "What are the potential safety risks or pedestrian hazards in this scene?",
        "Is it safe to park or maneuver here? Explain why.",
        "Describe the traffic flow and any obstacles to watch out for.",
    ]
    return [[str(img), prompts[i % len(prompts)]] for i, img in enumerate(sample_files[:3])]


with gr.Blocks(title="Smart City VQA Agent") as demo:
    gr.Markdown("# Woven City Multimodal VQA Agent")
    gr.Markdown(
        "AI Assistant for urban safety analysis and autonomous driving support, "
        "powered by **SigLIP**, **FAISS**, and **Google Gemini**."
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(type="pil", label="Current Camera View")
            input_txt = gr.Textbox(
                label="Instruction / Question",
                placeholder="Ex: Is it safe to park here?",
                lines=2,
            )
            btn = gr.Button("Analyze Scene", variant="primary")

        with gr.Column(scale=1):
            output_txt = gr.Textbox(label="Agent Reasoning", lines=12)
            output_gallery = gr.Gallery(
                label="Retrieved Historical Context (FAISS)",
                columns=2,
                height="auto",
            )

    examples = _build_examples()
    if examples:
        gr.Examples(
            examples=examples,
            inputs=[input_img, input_txt],
            label="Sample Urban Scenes",
        )

    btn.click(predict, inputs=[input_img, input_txt], outputs=[output_txt, output_gallery])

if __name__ == "__main__":
    share_enabled = os.getenv("GRADIO_SHARE", "false").lower() == "true"
    demo.launch(theme=gr.themes.Soft(), share=share_enabled)
