# project-clipper

Command-line tools that turn a long video into vertical clips with burned-in subtitles, then help you schedule and publish them. Everything except the optional Gemini calls and the uploads runs on your own machine.

I built it for my own channel. You run it with your own keys and your own accounts; there is no hosted version.

> **Only cut video you own or have permission to use.** The tools can't check that for you. They only take video files you already have; they don't download anything from YouTube or other sites.

## How it works

`run.py` takes a video file and goes through six steps:

1. **Ingest.** Checks the file and reads its length and size.
2. **Audio.** ffmpeg extracts 16 kHz mono.
3. **Transcribe.** faster-whisper returns the text with a timestamp per word. Long recordings are transcribed in overlapping slices, because loading a two-hour podcast at once ran out of memory.
4. **Select.** Gemini picks the segments from the transcript. Without a key, an offline heuristic scores hook words, speech density and clean endings. Both cut on sentence edges.
5. **Render.** Each camera shot is cropped to 9:16 around the largest face OpenCV finds. A shot without a face is shown whole over a blurred background. Subtitles highlight the word being spoken, and audio is normalised to -14 LUFS.
6. **Clean up.** Deletes the extracted audio and the subtitle files. Your video isn't touched. The transcript stays in `work/`, because `rerender.py` needs it.

Three edits are off by default and can be switched on in `config.toml`: a text box with a hook over the first seconds, a cold open that plays the clip's sharpest line first, and jump cuts that remove pauses. The first two need a Gemini key.

You get numbered MP4 files and a `manifest.json` with the timestamps, transcript and reason for each clip, in `output/<job>/`.

The other scripts work from that folder:

| Script | What it does |
|---|---|
| `rerender.py` | Renders clips again from the same segments after you change the framing or edit a hook |
| `frame_check.py` | Makes a contact sheet per clip, so you can spot bad framing without watching everything |
| `schedule.py` | Writes captions per platform and queues clips inside daily limits, minimum gaps and posting hours |
| `publish.py` | Uploads queued clips to YouTube, Facebook Pages and Instagram through their official APIs |

## Install

You need Python 3.11 or newer, and `ffmpeg` and `ffprobe` on your PATH.

```bash
git clone https://github.com/ramaraihan12/project-clipper.git
cd project-clipper
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp config.example.toml config.toml
```

**With an NVIDIA GPU**, also run `pip install -r requirements-gpu.txt`. On Linux, point `LD_LIBRARY_PATH` at those libraries as the [faster-whisper README](https://github.com/SYSTRAN/faster-whisper#gpu) describes.

**Without one**, set `whisper_device = "cpu"` and `whisper_compute_type = "int8"` in `config.toml`. Transcription is much slower on a CPU; a smaller `whisper_model` such as `small` helps. Rendering tries NVENC first and falls back to libx264.

The Whisper model is downloaded from Hugging Face on the first run.

## Make some clips

No key needed for this:

```bash
python run.py video.mp4 --no-gemini
python run.py video.mp4 --job episode-12 --clips 8 --min 25 --max 55
python run.py --help
```

Every other setting is in `config.toml`, with comments. The `[campaign]` section holds the rules of a brief: what clips must be about, what they must avoid, required hashtags and mentions, and which sources are allowed. If a brief restricts the subject and Gemini isn't available, the run stops, since the heuristic can't tell what a clip is about.

## Your own keys

Nothing is bundled, and the pipeline runs without any of these.

**Gemini** (selection, on-screen hooks, captions). Create a key in [Google AI Studio](https://aistudio.google.com/apikey) and set it in your environment:

```bash
cp .env.example .env             # then fill it in
set -a; . ./.env; set +a         # PowerShell: $env:GEMINI_API_KEY = "..."
```

**YouTube.** Create an OAuth client of type *Desktop app* in a Google Cloud project with the YouTube Data API enabled, save it as `secrets/client_secret.json`, and run `python publish.py auth`. YouTube keeps uploads from a project private until that project passes its API audit.

**Facebook and Instagram.** Create a Meta app, put its credentials in `secrets/meta_app.json` as `{"app_id": "...", "app_secret": "..."}`, and run `python publish.py meta-auth`. It lists the permissions the token needs. Instagram has to be a professional account linked to your Page.

Tokens are stored in `secrets/`. Git ignores that folder along with everything else that `.gitignore` doesn't list by name, so `config.toml`, `.env`, videos, transcripts and the queue stay out of commits.

## Schedule and publish

```bash
python schedule.py add output/episode-12 --dry-run -v    # see the captions and times first
python schedule.py add output/episode-12
python publish.py due --dry-run
python publish.py due
```

Nothing runs in the background: `due` publishes what is due at the moment you call it. TikTok has no uploader here, so `python schedule.py export tiktok` writes a checklist with the captions for posting by hand.

**Before you publish for real:**

- Instagram has no draft setting here. `publish.py due` and `publish.py instagram` both post live.
- `publish.py <platform>` without `--due` sends every pending item for that platform at once, whatever its scheduled time. Use `due`, or add `--due`, to follow the schedule.
- The example config keeps YouTube uploads private and Facebook posts as drafts. Without a `config.toml`, Facebook posts go live.
- Hooks, titles and captions can come from a model. Read them before they go out.

## What leaves your machine

- With a Gemini key set, transcript text goes to Google: up to 60,000 characters for selection, then the text of each selected clip for hooks and captions, along with the brief in `[campaign]`. That includes `schedule.py add --dry-run` and `rerender.py --rehook`. `--no-gemini` turns it off for `run.py` and `schedule.py add`.
- `publish.py` sends the clip and its caption to the platform you publish to.

## Limits

- Gemini only sees the first 60,000 characters of a transcript, so it won't pick anything from the end of a very long recording.
- Face detection is OpenCV's frontal-face cascade. It misses profiles and sometimes takes an object for a face. The crop is fixed within a shot and doesn't follow someone walking.
- The heuristic knows hook words in English and Indonesian only.
- Subtitles use Arial unless you set another installed font. No font is included.
- I run it on Windows with an NVIDIA GPU. CI runs the tests on Linux, without a GPU and without calling any API.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests need no keys and no network. The ones that render video are skipped if ffmpeg isn't installed.

## The HTML pages

`index.html`, `privacy.html` and `terms.html` are the [pages I published](https://ramaraihan.is-a.dev/project-clipper/) for the YouTube API audit of my own copy of this app. They cover my use of the YouTube API, not yours. If you set up your own API project, write your own.

## License

[MIT](LICENSE). The dependencies keep their own licenses.
