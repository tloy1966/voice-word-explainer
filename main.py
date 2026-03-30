"""
Voice Word Explainer — Extract words from audio and explain vocabulary.
Uses Azure AI Speech for transcription and Azure OpenAI for explanations.
"""

import sys
import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.progress import Progress

load_dotenv()
console = Console()


# ---------------------------------------------------------------------------
# 1. Speech-to-Text: Azure AI Speech with word-level timestamps
# ---------------------------------------------------------------------------
def transcribe_audio(audio_path: str) -> list[dict]:
    """Transcribe audio and return word-level results with timestamps."""
    import azure.cognitiveservices.speech as speechsdk

    key = os.getenv("AZURE_SPEECH_KEY")
    region = os.getenv("AZURE_SPEECH_REGION")
    if not key or not region:
        console.print("[red]❌ Missing AZURE_SPEECH_KEY or AZURE_SPEECH_REGION in .env[/red]")
        sys.exit(1)

    speech_config = speechsdk.SpeechConfig(subscription=key, region=region)
    speech_config.speech_recognition_language = "en-US"
    speech_config.request_word_level_timestamps()
    speech_config.output_format = speechsdk.OutputFormat.Detailed

    audio_config = speechsdk.audio.AudioConfig(filename=audio_path)
    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config, audio_config=audio_config
    )

    all_words = []
    full_text_parts = []
    done = False

    def on_recognized(evt):
        result = evt.result
        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            full_text_parts.append(result.text)
            detailed = json.loads(result.json)
            best = detailed.get("NBest", [{}])[0]
            for w in best.get("Words", []):
                all_words.append({
                    "word": w["Word"],
                    "offset_ms": w["Offset"] // 10_000,   # ticks → ms
                    "duration_ms": w["Duration"] // 10_000,
                    "confidence": w.get("Confidence", 0),
                })

    def on_session_stopped(evt):
        nonlocal done
        done = True

    def on_canceled(evt):
        nonlocal done
        if evt.cancellation_details.reason == speechsdk.CancellationReason.Error:
            console.print(f"[red]❌ Speech error: {evt.cancellation_details.error_details}[/red]")
        done = True

    recognizer.recognized.connect(on_recognized)
    recognizer.session_stopped.connect(on_session_stopped)
    recognizer.canceled.connect(on_canceled)

    console.print(f"\n🎙️  Transcribing: [cyan]{audio_path}[/cyan]")
    recognizer.start_continuous_recognition()
    while not done:
        time.sleep(0.5)
    recognizer.stop_continuous_recognition()

    full_text = " ".join(full_text_parts)
    console.print(f"\n📝 Full transcript:\n[green]{full_text}[/green]\n")
    console.print(f"   Found [bold]{len(all_words)}[/bold] words\n")

    return all_words


# ---------------------------------------------------------------------------
# 2. Word Explanation: Azure OpenAI
# ---------------------------------------------------------------------------
def explain_words(words: list[dict]) -> list[dict]:
    """Use Azure OpenAI to explain each unique word."""
    from openai import AzureOpenAI

    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_KEY")
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

    if not endpoint or not api_key:
        console.print("[red]❌ Missing AZURE_OPENAI_ENDPOINT or AZURE_OPENAI_KEY in .env[/red]")
        sys.exit(1)

    client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version="2024-12-01-preview",
    )

    # Deduplicate words
    unique_words = list(dict.fromkeys(w["word"].lower() for w in words))
    console.print(f"📖 Explaining [bold]{len(unique_words)}[/bold] unique words...\n")

    # Batch words (up to 30 per API call to stay within token limits)
    explanations = {}
    batch_size = 30

    with Progress() as progress:
        task = progress.add_task("Explaining...", total=len(unique_words))

        for i in range(0, len(unique_words), batch_size):
            batch = unique_words[i : i + batch_size]
            word_list = ", ".join(batch)

            prompt = f"""You are an English vocabulary teacher helping a non-native speaker.
For each word below, provide a JSON array with objects containing:
- "word": the word
- "phonetic": IPA pronunciation
- "pos": part of speech (noun, verb, adj, adv, etc.)
- "definition": clear, simple definition (1 sentence)
- "example": one example sentence using the word
- "level": difficulty level (basic / intermediate / advanced)

Words: {word_list}

Return ONLY the JSON array, no markdown fences."""

            try:
                response = client.chat.completions.create(
                    model=deployment,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=3000,
                )
                content = response.choices[0].message.content.strip()
                # Strip markdown code fences if present
                if content.startswith("```"):
                    content = content.split("\n", 1)[1]
                    content = content.rsplit("```", 1)[0]

                batch_results = json.loads(content)
                for item in batch_results:
                    explanations[item["word"].lower()] = item
            except Exception as e:
                console.print(f"[yellow]⚠️  API error for batch: {e}[/yellow]")

            progress.update(task, advance=len(batch))

    # Merge explanations back into word list
    for w in words:
        key = w["word"].lower()
        if key in explanations:
            w.update(explanations[key])
        else:
            w["definition"] = "(no explanation available)"

    return words


# ---------------------------------------------------------------------------
# 3. Output: Console table + HTML report
# ---------------------------------------------------------------------------
def print_table(words: list[dict]):
    """Print a rich table to the console."""
    table = Table(title="🎓 Vocabulary Breakdown", show_lines=True)
    table.add_column("#", style="dim", width=4)
    table.add_column("Word", style="bold cyan", width=15)
    table.add_column("Phonetic", width=15)
    table.add_column("POS", width=6)
    table.add_column("Level", width=12)
    table.add_column("Definition", width=35)
    table.add_column("Example", width=40)
    table.add_column("Time", width=8)

    seen = set()
    idx = 0
    for w in words:
        key = w["word"].lower()
        if key in seen:
            continue
        seen.add(key)
        idx += 1

        level = w.get("level", "")
        level_color = {"basic": "green", "intermediate": "yellow", "advanced": "red"}.get(level, "white")
        time_str = f"{w['offset_ms'] / 1000:.1f}s"

        table.add_row(
            str(idx),
            w["word"],
            w.get("phonetic", ""),
            w.get("pos", ""),
            f"[{level_color}]{level}[/{level_color}]",
            w.get("definition", ""),
            w.get("example", ""),
            time_str,
        )

    console.print(table)


def generate_html_report(words: list[dict], audio_path: str, output_dir: str):
    """Generate an interactive HTML report."""
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(audio_path).stem
    output_path = os.path.join(output_dir, f"{stem}_report.html")

    seen = set()
    unique_words = []
    for w in words:
        key = w["word"].lower()
        if key not in seen:
            seen.add(key)
            unique_words.append(w)

    stats = {
        "total": len(words),
        "unique": len(unique_words),
        "basic": sum(1 for w in unique_words if w.get("level") == "basic"),
        "intermediate": sum(1 for w in unique_words if w.get("level") == "intermediate"),
        "advanced": sum(1 for w in unique_words if w.get("level") == "advanced"),
    }

    rows_html = ""
    for i, w in enumerate(unique_words, 1):
        level = w.get("level", "unknown")
        badge_color = {"basic": "#4caf50", "intermediate": "#ff9800", "advanced": "#f44336"}.get(level, "#999")
        rows_html += f"""
        <tr>
            <td>{i}</td>
            <td class="word">{w['word']}</td>
            <td class="phonetic">{w.get('phonetic','')}</td>
            <td>{w.get('pos','')}</td>
            <td><span class="badge" style="background:{badge_color}">{level}</span></td>
            <td>{w.get('definition','')}</td>
            <td class="example">{w.get('example','')}</td>
            <td>{w['offset_ms']/1000:.1f}s</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Vocabulary Report — {stem}</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; margin: 2rem; background: #f5f5f5; }}
  h1 {{ color: #1a73e8; }}
  .stats {{ display: flex; gap: 1rem; margin: 1rem 0 2rem; }}
  .stat-card {{ background: white; padding: 1rem 1.5rem; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,.1); }}
  .stat-card .num {{ font-size: 2rem; font-weight: bold; color: #1a73e8; }}
  table {{ width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,.1); }}
  th {{ background: #1a73e8; color: white; padding: 12px; text-align: left; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #eee; }}
  tr:hover {{ background: #f0f7ff; }}
  .word {{ font-weight: bold; color: #1a73e8; font-size: 1.1rem; }}
  .phonetic {{ color: #666; font-style: italic; }}
  .example {{ color: #555; font-style: italic; }}
  .badge {{ color: white; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; }}
  input#search {{ padding: 10px; width: 300px; border: 1px solid #ddd; border-radius: 6px; margin-bottom: 1rem; font-size: 1rem; }}
</style>
</head>
<body>
<h1>🎓 Vocabulary Report</h1>
<p>Source: <code>{stem}</code> — {stats['total']} total words, {stats['unique']} unique</p>

<div class="stats">
  <div class="stat-card"><div class="num">{stats['unique']}</div>Unique Words</div>
  <div class="stat-card"><div class="num" style="color:#4caf50">{stats['basic']}</div>Basic</div>
  <div class="stat-card"><div class="num" style="color:#ff9800">{stats['intermediate']}</div>Intermediate</div>
  <div class="stat-card"><div class="num" style="color:#f44336">{stats['advanced']}</div>Advanced</div>
</div>

<input type="text" id="search" placeholder="🔍 Filter words..." onkeyup="filterTable()">

<table id="wordTable">
<thead><tr>
  <th>#</th><th>Word</th><th>Phonetic</th><th>POS</th><th>Level</th><th>Definition</th><th>Example</th><th>Time</th>
</tr></thead>
<tbody>{rows_html}</tbody>
</table>

<script>
function filterTable() {{
  const q = document.getElementById('search').value.toLowerCase();
  document.querySelectorAll('#wordTable tbody tr').forEach(row => {{
    row.style.display = row.textContent.toLowerCase().includes(q) ? '' : 'none';
  }});
}}
</script>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    console.print(f"\n📄 HTML report saved: [cyan]{output_path}[/cyan]")
    return output_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        console.print("[bold]Usage:[/bold] python main.py <audio_file>")
        console.print("  Supported: .wav, .mp3, .ogg, .flac, .m4a")
        sys.exit(1)

    audio_path = sys.argv[1]
    if not os.path.isfile(audio_path):
        console.print(f"[red]❌ File not found: {audio_path}[/red]")
        sys.exit(1)

    # Convert non-WAV to WAV (Azure Speech SDK prefers WAV)
    if not audio_path.lower().endswith(".wav"):
        console.print("🔄 Converting to WAV format...")
        from pydub import AudioSegment

        audio = AudioSegment.from_file(audio_path)
        wav_path = str(Path(audio_path).with_suffix(".wav"))
        audio.export(wav_path, format="wav")
        audio_path = wav_path
        console.print(f"   Converted to: [cyan]{wav_path}[/cyan]")

    # Step 1: Transcribe
    words = transcribe_audio(audio_path)
    if not words:
        console.print("[yellow]⚠️  No words detected in the audio.[/yellow]")
        sys.exit(0)

    # Step 2: Explain
    words = explain_words(words)

    # Step 3: Output
    print_table(words)
    output_dir = os.path.join(os.path.dirname(audio_path) or ".", "output")
    generate_html_report(words, audio_path, output_dir)

    # Save raw JSON for further analysis
    json_path = os.path.join(output_dir, f"{Path(audio_path).stem}_words.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(words, f, indent=2, ensure_ascii=False)
    console.print(f"📊 Raw data saved: [cyan]{json_path}[/cyan]")


if __name__ == "__main__":
    main()
