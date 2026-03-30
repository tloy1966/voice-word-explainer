# Voice Word Explainer

Extract words from audio files and get vocabulary explanations — built for English learners.

## Architecture

```
Audio File (.wav/.mp3)
    │
    ▼
Azure AI Speech (STT)  ──→  Word-level transcription with timestamps
    │
    ▼
Azure OpenAI / Dictionary API  ──→  Word explanation (definition, pronunciation, examples)
    │
    ▼
HTML Report  ──→  Interactive vocabulary report
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in your Azure keys:
   ```bash
   copy .env.example .env
   ```

3. Run:
   ```bash
   python main.py your_audio.wav
   ```

## Output

- Console: word-by-word breakdown with definitions
- HTML report: `output/<filename>_report.html`
