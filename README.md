# nemotron-stt

Local, offline push-to-talk dictation for Linux. Press a keyboard shortcut, speak, and the recognized text is typed into whatever window has focus (browsers, terminals, editors, Electron apps).

It runs NVIDIA's [Nemotron Speech Streaming (EN, 0.6B)](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) model through NeMo. The model stays loaded in a background systemd user service, so there is no start-up delay when you toggle dictation. There is no Docker, no web UI, and no network access after the first model download.

## How it works

```
GNOME shortcut (Ctrl+Space)
        │
        ▼
 nemotron-toggle ──SIGUSR1──▶ nemotron_type.py  (systemd user service, model already loaded)
                                   │
        mic ─▶ cache-aware streaming inference (NeMo conformer_stream_step)
                                   │   partial text is shown in the service log only
                                   ▼
                          pause detected (silence)
                                   │
                                   ▼
              final text typed via /dev/uinput (virtual keyboard)
```

- **Toggle:** the shortcut runs a tiny script that sends `SIGUSR1` to the service. No terminal and no global key-listener library is needed.
- **Streaming inference:** audio is fed through the model's cache-aware streaming path, so each chunk sees earlier context without reprocessing it.
- **Commit on pause:** nothing is typed while you speak. The RNNT decoder keeps revising its hypothesis as it hears more audio, and typing mid-sentence produced duplicated and wrong words. The final text for each utterance is typed once, when you pause.
- **Typing:** [python-uinput](https://pypi.org/project/python-uinput/) creates a virtual keyboard in the kernel, so it works on Wayland and X11 and in every application. There is no `ydotoold` daemon and no external typing command.

## Requirements

- Ubuntu (or another Linux) with GNOME. Tested on Wayland. Anything that supports custom shortcuts and systemd user services should work.
- Python 3.10+ (tested with 3.12).
- A working microphone.
- About 2.5 GB of disk for the model download, plus several GB of RAM while it is loaded.
- A GPU is optional. The model runs on CPU, but decoding is slower there.

## Install

### 1. System packages

```bash
sudo apt install build-essential python3-dev python3-venv portaudio19-dev libudev-dev
```

`portaudio19-dev` is needed to build PyAudio and `libudev-dev` to build python-uinput.

### 2. Clone and create the virtualenv

The service file expects the project at `~/nemotron-stt` with the virtualenv in `./venv`.

```bash
git clone https://github.com/OzMaatuk/nemotron-stt.git ~/nemotron-stt
cd ~/nemotron-stt
python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install torch torchaudio
pip install 'nemo_toolkit[asr]' pyaudio numpy python-uinput
```

The first run downloads the model (about 2.5 GB) into the Hugging Face cache.

### 3. Allow access to /dev/uinput

```bash
sudo modprobe uinput
echo uinput | sudo tee /etc/modules-load.d/uinput.conf

echo 'KERNEL=="uinput", MODE="0660", GROUP="input", OPTIONS+="static_node=uinput"' \
  | sudo tee /etc/udev/rules.d/99-uinput.rules
sudo udevadm control --reload-rules && sudo udevadm trigger

sudo usermod -aG input $USER
```

Then **log out and back in** so the group change takes effect. Check with `groups`, which should list `input`.

> **Security note:** membership in the `input` group also lets a process read raw keyboard and mouse events from `/dev/input/*`. If that concerns you, create a dedicated group for `/dev/uinput` in the udev rule instead of using `input`.

### 4. Install the background service

```bash
mkdir -p ~/.config/systemd/user
cp nemotron-stt.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now nemotron-stt
```

Wait for the model to load (watch the log), then look for `Ready. PID=...`:

```bash
journalctl --user -u nemotron-stt -f
```

### 5. Install the toggle script and shortcut

```bash
mkdir -p ~/.local/bin
install -m 755 nemotron-toggle ~/.local/bin/nemotron-toggle
```

Open **Settings → Keyboard → Keyboard Shortcuts → Custom Shortcuts** and add:

| Field    | Value                                         |
| -------- | --------------------------------------------- |
| Name     | Nemotron STT toggle                           |
| Command  | `/home/YOUR_USER/.local/bin/nemotron-toggle`  |
| Shortcut | `Ctrl+Space`                                  |

Use the absolute path in the command. GNOME does not expand `~`. If `Ctrl+Space` does nothing, another component (often an input-method framework) may already be using it, so pick a different shortcut.

## Usage

1. Click into any text field.
2. Press the shortcut to start listening. The log shows `🔴 ON`.
3. Speak, then pause. The recognized text is typed, followed by a space.
4. Press the shortcut again to stop. Any text still pending is typed first, and the log shows `⏸  OFF`.

## Configuration

Edit the constants at the top of `nemotron_type.py`, then run `systemctl --user restart nemotron-stt`.

| Setting           | Default | Meaning |
| ----------------- | ------- | ------- |
| `CHUNK_STEPS`     | `8`     | Encoder steps (80 ms each) per inference call. 8 gives 640 ms chunks. Larger values give more context and better accuracy but coarser updates. |
| `LOOKAHEAD_MS`    | `480`   | Right-context the encoder may look ahead. The model only supports `0`, `80`, `480` and `1040`. Higher values are more accurate but add latency. |
| `SILENCE_RESET`   | `6`     | Number of consecutive silent chunks that end an utterance. |
| `SILENCE_RMS`     | `None`  | Silence threshold. `None` auto-calibrates from room noise at start-up. Set a number to fix it. |
| `MODEL_NAME`      | `nvidia/nemotron-speech-streaming-en-0.6b` | Hugging Face model id. |

**Pause needed before text appears** = `SILENCE_RESET × CHUNK_STEPS × 80 ms`. With the defaults that is 6 × 640 ms ≈ **3.8 seconds**. If that feels slow, lower `SILENCE_RESET` (3 gives about 1.9 s) or `CHUNK_STEPS`.

The silence threshold is measured once, while the service starts. Keep the room quiet during that moment (the log prints `Calibrating mic …`), or set `SILENCE_RMS` manually.

## Limitations

- **English only.** The multilingual Nemotron 3.5 ASR model cannot be loaded with the pip release of NeMo (it fails with `No module named 'nemo.collections.asr.models.rnnt_bpe_models_prompt'`). It needs a newer NeMo build than the one on PyPI.
- **US keyboard layout, ASCII only.** Text is typed as raw key codes using a built-in US keymap, so the active keyboard layout must be US/English when you dictate. Characters outside the map are skipped.
- **Text appears after you pause, not word by word.** This is deliberate (see How it works).
- **CPU speed.** On CPU, inference can fall behind real time. Audio that piled up while the model was busy is discarded after each utterance. If you lose words, try a smaller `CHUNK_STEPS`.
- **Beam search is not used.** The streaming beam decoder in current NeMo fails on the first chunk, so decoding is greedy.

## Troubleshooting

**The shortcut does nothing**
- Check the service: `systemctl --user status nemotron-stt`.
- Check the PID file exists: `cat ~/.cache/nemotron-stt.pid`.
- Test the signal by hand: `~/.local/bin/nemotron-toggle` and watch `journalctl --user -u nemotron-stt -f`. If this works, the problem is the GNOME shortcut (path, or a shortcut conflict).

**`ERROR opening /dev/uinput`**
- Confirm you are in the `input` group (`groups`) and that you logged out and back in.
- Confirm the module and permissions: `ls -l /dev/uinput`. It should be group `input` with mode `0660`.

**Nothing is typed, or the wrong characters appear**
- Make sure the active keyboard layout is US/English.
- Confirm the log shows the recognized text. If it does not, the problem is audio, not typing.

**Words are missing or wrong**
- Increase `CHUNK_STEPS` or `LOOKAHEAD_MS` (within the supported values).
- Restart the service in a quiet room so the silence threshold calibrates correctly.
- Check that the right microphone is the system default.

**Lots of `ALSA lib ...` and `jack server is not running` lines at start-up**
- These come from PyAudio probing audio devices and are harmless.

**`No module named 'nemo.collections.asr.models.rnnt_bpe_models_prompt'`**
- You are loading the multilingual Nemotron 3.5 model. Use the English model in `MODEL_NAME`.

## Uninstall

```bash
systemctl --user disable --now nemotron-stt
rm ~/.config/systemd/user/nemotron-stt.service ~/.local/bin/nemotron-toggle
rm -f ~/.cache/nemotron-stt.pid
systemctl --user daemon-reload
```

Remove the custom shortcut in GNOME Settings, and delete `~/nemotron-stt`. The model cache lives in `~/.cache/huggingface/hub` if you want to reclaim the space.

## Credits

- [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) and the Nemotron Speech Streaming model. Check the model card for the model's license terms.
- [python-uinput](https://pypi.org/project/python-uinput/) for kernel-level typing.
