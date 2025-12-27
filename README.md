# AI Arabic Conversation

A small Arabic conversational QA project focused on Saudi-related questions. It includes a trained seq2seq model, TF-IDF similarity fallback, and a lightweight Flask API for serving predictions.

## Table of Contents

- **Overview:** short project summary
- **Repository Structure:** important files and folders
- **Requirements:** packages and environment
- **Setup:** local install and data
- **Run:** how to start the API and call endpoints
- **Usage Examples:** example requests
- **Notes & Troubleshooting:** common issues and fixes
- **Development:** training / notebooks / contributions

## Overview

This repository contains model artifacts, preprocessing tools, and a small Flask service to serve predictions. The system answers Arabic questions (targeting Saudi-related queries) using:

- a seq2seq model (`weights/model.h5`) for learned responses;
- a TF-IDF + cosine-similarity fallback against `data/saudi_qa.csv` question set;
- helper code and preprocessing saved in `tokenizer`, `vectorizer`, `question_vectors`, and `deploy/text_preprocessor`.

## Repository Structure

- `deploy/` : API and model-loader utilities
  - `deploy/api.py` : Flask app exposing `/` and `/predict` endpoints
  - `deploy/load_model.py` : loads the Keras model and helper functions used by the API
  - `deploy/text_preprocessor` : serialized preprocessing artifacts (joblib)
  - `deploy/sounds/` : (optional) folder used for voice file handling
- `data/` : dataset files
  - `data/saudi_qa.csv` : question list used for TF-IDF matching
- `weights/` : saved model weights (also `model.h5` at repo root in this project)
- `tokenizer`, `vectorizer`, `question_vectors` : serialized artifacts (joblib files)
- `model.ipynb`, `model 2.ipynb` : training and experimentation notebooks

## Requirements

- Python 3.8+
- Packages used by the code (install with pip):

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install tensorflow pandas numpy scikit-learn joblib pydub gTTS torch torchaudio transformers flask nltk
```

Notes:
- `torch`/`torchaudio` may require a platform-specific wheel (see PyTorch installation instructions) for GPU support.
- If you prefer, create a `requirements.txt` from the list above.

## Setup

1. Ensure the repository files (model artifacts) are present: `model.h5`, `tokenizer`, `vectorizer`, `question_vectors`, and `deploy/text_preprocessor`.
2. Create and activate a virtual environment (see the command above) and install dependencies.
3. Download NLTK data used in `deploy/load_model.py` (if not present):

```python
python -c "import nltk; nltk.download('punkt')"
```

4. Validate paths: `deploy/load_model.py` references some files using backslashes (Windows style). On Linux/macOS you may need to update those paths to use forward slashes. For example, open `deploy/load_model.py` and change occurrences of `"data\saudi_qa.csv"` to `"data/saudi_qa.csv"` and `r'deploy\text_preprocessor'` to `"deploy/text_preprocessor"`.

## Running the API

Start the Flask service:

```bash
python deploy/api.py
```

This will run the app locally at `http://127.0.0.1:5000` (default from `api.py`). The model is loaded at import time by `deploy/load_model.py`, so startup may take some time depending on hardware.

### Endpoints

- `GET /` : simple health endpoint returning "Hello world"
- `POST /predict` : expects form field `txt` (text question) and returns JSON `{Question, Response, uid}`

The `/predict` handler (in `deploy/api.py`) uses `deploy/load_model.py`'s `chatbot_response` function to produce replies.

The repository also contains a commented-out voice endpoint (`predict_voice`) in `deploy/api.py` that expects a file upload; it saves the uploaded audio into `deploy/sounds/` and then converts speech to text. That endpoint is not active by default.

## Usage Examples

Send a text question with `curl`:

```bash
curl -X POST -F "txt=ما هي عاصمة السعودية؟" http://127.0.0.1:5000/predict
```

Expected JSON response example:

```json
{ "Question": "ما هي عاصمة السعودية؟", "Response": "الرد النموذجي...", "uid": "bot" }
```

## Notes & Troubleshooting

- Missing artifacts: If `model.h5`, `tokenizer`, `vectorizer`, or `question_vectors` are missing the API will raise errors on import. Place the serialized artifacts at the repository root or update the paths in `deploy/load_model.py`.
- Windows path strings: `deploy/load_model.py` includes Windows-style backslashes in some joblib load paths; replace them with forward slashes on Linux/macOS.
- Large model load: loading `model.h5` can be memory- and time-consuming. If you have limited RAM or CPU, consider running the API on a machine with more resources.
- Torch issues: if `torch`/`torchaudio` fail to install, follow official PyTorch instructions for your OS and CUDA configuration.

## Development & Training

- The notebooks `model.ipynb` and `model 2.ipynb` demonstrate training and experimentation steps. Use them to retrain or adapt the seq2seq model.
- Saved weights are in `weights/` and `model.h5` (root). If you retrain, export weights to the same file/path or update `deploy/load_model.py` accordingly.

## Contributing

Contributions are welcome. Suggested next tasks:

- Add a `requirements.txt` and CI test that validates `deploy/api.py` starts.
- Containerize the app with Docker for easier deployment.
- Add unit tests for the similarity fallback and response pipeline.

## License

This repository has no license file. Add a `LICENSE` if you intend to open-source the code.

---

If you'd like, I can also:

- create a `requirements.txt` from the packages listed above;
- fix Linux path separators in `deploy/load_model.py` and create the `README.md` file in the repo (already created here);
- add a simple Dockerfile and instructions to containerize the Flask app.

