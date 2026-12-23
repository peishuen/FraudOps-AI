'''
app.py
Entrypoint for Hugging Face Spaces.
Launches the FastAPI and Tailwind CSS FraudOps AI dashboard on port 7860.
'''

import os
import uvicorn


def main():
    '''Start the FastAPI server on the port expected by Hugging Face Spaces.'''
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("api:app", host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
