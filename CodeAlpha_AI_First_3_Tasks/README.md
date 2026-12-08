
# CodeAlpha AI Internship — First 3 Tasks

This repository implements the first three tasks from the supplied CodeAlpha AI task sheet. A single Gradio app provides three separate tabs.

## Included tasks

### Task 1 — Language Translation Tool
- Text input and source/target language selection.
- Uses a translation REST API.
- Supports Google Cloud Translation (API key) or LibreTranslate.
- Displays the translated result.

### Task 2 — Chatbot for FAQs
- FAQ questions and answers are stored in `data/faqs.json`.
- NLTK tokenization and Porter stemming are used for preprocessing.
- TF-IDF converts FAQ questions into vectors.
- Cosine similarity selects the closest FAQ answer.
- A simple Gradio chat interface is provided.

### Task 3 — Music Generation with AI
- Reads MIDI files using `music21`.
- Converts notes into pitch sequences.
- Trains an LSTM-based deep learning model using TensorFlow/Keras.
- Generates new note sequences and exports them as a MIDI file.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```

## Configure translation API

Copy `.env.example` to `.env`.

**Google Cloud Translation:** add your Google Cloud API key to `GOOGLE_TRANSLATE_API_KEY`. The Cloud Translation API must be enabled and billing/configuration must be completed in Google Cloud.

**LibreTranslate:** if the Google key is empty, the app uses `LIBRETRANSLATE_URL`. Public LibreTranslate instances may have rate limits, availability limits, or require an API key. You can set the URL and key for an instance you are allowed to use.

## Run the Gradio application

```powershell
python app.py
```

Open the local Gradio URL printed in the terminal (usually `http://127.0.0.1:7860`).

## Task 2 — Customize the FAQ data

Edit `data/faqs.json`. Keep the format:

```json
[
  {
    "question": "Your question?",
    "answer": "Your answer."
  }
]
```

Restart the app after changing the FAQ file.

## Task 3 — Train the LSTM model

1. Collect MIDI files (for example, public-domain or appropriately licensed classical MIDI files).
2. In the Gradio app, open **AI Music Generation** and upload `.mid` or `.midi` files.
3. Click **Train LSTM model** and wait for training to finish.
4. Enter optional starting MIDI pitches, choose the number of notes and temperature.
5. Click **Generate MIDI** and download the generated `.mid` file.

You can also place MIDI files in `data/midi/` and run:
```powershell
python train_music.py
```

**Dataset/model note:** No third-party MIDI dataset or pretrained model is bundled. You must provide MIDI training files. Training time and output quality depend on dataset size, variety, and hardware. A small dataset is suitable for demonstrating the pipeline, not for producing professional compositions.

## GitHub submission

The CodeAlpha instructions specify a repository named `CodeAlpha_ProjectName`, complete source code uploaded to GitHub, a LinkedIn video explanation with the repository link, and submission through the form shared in the WhatsApp group.

You can use three separate repositories if your coordinator expects one repository per task:
- `CodeAlpha_LanguageTranslationTool`
- `CodeAlpha_FAQChatbot`
- `CodeAlpha_MusicGeneration`

Or keep this combined repository and name it `CodeAlpha_AI_Projects` if one combined submission is accepted.

## Important practical notes

- The FAQ data is sample/demo content. Replace it with FAQs for your chosen product or topic.
- Translation requires a reachable API endpoint and valid API configuration.
- Music training requires valid MIDI files and TensorFlow/music21 installed correctly.
- Do not upload API keys, `.env`, private data, or large copyrighted datasets to GitHub.
