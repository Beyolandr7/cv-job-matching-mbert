import inspect
import os
import sys

# Disable Gradio SSR proxy before importing gradio so port 7860 stays free for Uvicorn.
os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr
import uvicorn

try:
    import spaces
except ImportError:  # Local development without Hugging Face ZeroGPU runtime
    spaces = None

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from core.config import settings  # noqa: E402
from main import app as fastapi_app  # noqa: E402

# Let Gradio serve `/` while keeping `/health`, `/docs`, and `/api/v1/*` on FastAPI.
fastapi_app.router.routes = [
    route for route in fastapi_app.router.routes if getattr(route, "path", None) != "/"
]


def _gpu_decorator(fn):
    return spaces.GPU(fn) if spaces is not None else fn


@_gpu_decorator
def check_runtime_status() -> str:
    return (
        f"Service '{settings.PROJECT_NAME}' siap melayani inferensi di "
        f"{settings.API_V1_STR}/matching/analyze (health: /health)."
    )


with gr.Blocks(title="CV - Job Matching mBERT API") as demo:
    gr.Markdown(
        f"""
        # {settings.PROJECT_NAME} Backend API

        Layanan backend **NER + Siamese mBERT + Cosine Similarity** aktif di port `7860`.

        - **Health Check:** [`/health`](/health)
        - **Swagger API Docs:** [`/docs`](/docs)
        - **API Prefix:** `{settings.API_V1_STR}` (`/matching/preset-jobs`, `/matching/analyze`, `/matching/validate`, `/matching/retrain`, `/matching/stats`, `/auth/login`)
        """
    )
    status_btn = gr.Button("Cek Status Layanan")
    status_out = gr.Textbox(label="Status Backend", interactive=False)
    status_btn.click(fn=check_runtime_status, outputs=status_out)

mount_kwargs = {"path": "/"}
if "ssr_mode" in inspect.signature(gr.mount_gradio_app).parameters:
    mount_kwargs["ssr_mode"] = False

app = gr.mount_gradio_app(fastapi_app, demo, **mount_kwargs)

if __name__ == "__main__":
    # Trigger Gradio/ZeroGPU startup registration hook on an alternate loopback port.
    try:
        launch_kwargs = {
            "prevent_thread_lock": True,
            "server_name": "127.0.0.1",
            "server_port": 7861,
            "quiet": True,
        }
        if "ssr_mode" in inspect.signature(demo.launch).parameters:
            launch_kwargs["ssr_mode"] = False
        demo.launch(**launch_kwargs)
    except Exception as exc:
        print(f"[Info] ZeroGPU registration hook notice: {exc}")

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")), reload=False)
