'''
app.py
Entrypoint for Hugging Face Spaces.
Mounts a minimal Gradio hook for ZeroGPU compatibility while serving the FastAPI + Tailwind UI at /.
'''

import os
import uvicorn
from api import app as fastapi_app

# Bind a minimal Gradio ZeroGPU hook when running on Hugging Face Spaces
app = fastapi_app
try:
    import gradio as gr
    import spaces

    @spaces.GPU
    def _zerogpu_health_hook():
        '''Satisfy Hugging Face ZeroGPU startup check.'''
        return "ready"

    with gr.Blocks() as _hf_demo:
        _btn = gr.Button("Health")
        _out = gr.Textbox()
        _btn.click(fn=_zerogpu_health_hook, inputs=[], outputs=[_out])

    # Mount Gradio at /gradio so / continues serving static/index.html
    app = gr.mount_gradio_app(fastapi_app, _hf_demo, path="/gradio")
except ImportError:
    pass


def main():
    '''Start the FastAPI server on the port expected by Hugging Face Spaces.'''
    port = int(os.getenv("GRADIO_SERVER_PORT", os.getenv("PORT", "7860")))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
