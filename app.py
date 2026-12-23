'''
app.py
Entrypoint for Hugging Face Spaces.
Launches the FastAPI and Tailwind CSS FraudOps AI dashboard on port 7860.
'''

import os
import uvicorn

# Register a lightweight ZeroGPU hook when running on Hugging Face ZeroGPU Spaces
try:
    import spaces

    @spaces.GPU
    def _zerogpu_health_hook():
        '''Satisfy Hugging Face ZeroGPU startup check.'''
        return True
except ImportError:
    pass


def main():
    '''Start the FastAPI server on the port expected by Hugging Face Spaces.'''
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("api:app", host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
