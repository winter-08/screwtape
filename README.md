# screwtape

Minimal local voice dictation for macOS and Linux.

Runs quantized NVIDIA Parakeet 0.6B GGUF models directly on Metal (macOS) or CPU SIMD, renders a native floating pill overlay and menu bar icon, and stores searchable dictation history in SQLite FTS5. Configured through a single TOML file with no settings window.

## Install

### Nix

```sh
nix profile add github:winter-08/screwtape
```

### Cargo

Requires Nightly Rust (Edition 2024) and `libsqlite3` (plus `pw-record`/`arecord` and `wtype`/`wl-copy` or `xdotool` on Linux):

```sh
cargo build --release
```

## Usage

Download a model and generate a starter config:

```sh
screwtape download --list
screwtape download parakeet-unified-en-0.6b-q8
screwtape init-config
```

Start the daemon:

```sh
screwtape daemon
```

Control a running daemon over its Unix socket (e.g. from window manager keybindings):

```sh
screwtape toggle
screwtape start | stop | cancel | paste-last | status
```

Transcribe a WAV file directly or search history:

```sh
screwtape transcribe clip.wav --model ~/.local/share/screwtape/models/parakeet-unified-en-0.6b-Q8_0.gguf
screwtape history --limit 20
screwtape history --search "query"
```

## Configuration

`~/.config/screwtape/config.toml` reloads automatically on save:

```toml
[engine]
# model = "~/.local/share/screwtape/models/parakeet-unified-en-0.6b-Q8_0.gguf"
backend = "metal" # metal | cpu | auto
# threads = 8

[audio]
# device = "" # empty = system default input

[input]
hotkey = "RightOption" # or combos like "Option+Space"
trigger_mode = "both"  # both | hold | toggle
tap_threshold_ms = 300
auto_paste = true
restore_clipboard = true

[ui]
show_hud = true
hud_position = "top" # top | bottom
show_tray = true

[replacements]
"screw tape" = "screwtape"
```

- **macOS:** Grant Accessibility permission to `screwtape` (or `Screwtape.app`) in *System Settings → Privacy & Security → Accessibility* for global hotkeys and auto-paste.
- **Linux:** Bind `screwtape toggle` in your compositor or window manager. Uses `pw-record` (falling back to `arecord`), `zwlr_layer_shell_v1` for the HUD (falling back to `notify-send`), and `wtype` / `wl-copy` / `xdotool` for paste.

## License

[MIT](LICENSE). Downloaded model weights remain under their upstream licenses (NVIDIA Open Model License for `parakeet-unified-en-0.6b-Q8_0.gguf`; CC-BY-4.0 for `parakeet-tdt-0.6b-v3-Q8_0.gguf`).
