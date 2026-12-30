# pi-speech

Speech to text and text to speech on this machine, as one executable: no Python, no libraries, no GPU. The voice plugin
(the folder above) ships it for six systems and runs it.

- **Speech to text:** Silero VAD 6.3 and Parakeet TDT 0.6B v3 (25 European languages).
- **Or, for a chosen language:** TinyASR by Telegram (78 languages and scripts). A language's pack, 29 to 38 MB, is
  downloaded when somebody first speaks it.
- **Text to speech:** Supertonic 3 (10 voices, 31 languages).
- **Models** are downloaded once into a data folder, about 1.1 GB, each file checked against its SHA-256; a download
  that broke goes on where it stopped.

```sh
pi-speech download --data ~/.cache/pi-speech
pi-speech check --data ~/.cache/pi-speech                 # says two sentences and hears them back
pi-speech say --data ~/.cache/pi-speech --out hello.wav "Hello there."
VOICE_TOKEN=secret PORT=8000 pi-speech serve --data ~/.cache/pi-speech
```

It listens on 127.0.0.1 unless `HOST` says otherwise. `PORT=0` takes a free port; the first line on standard output says
which: `{"listening": 43127}`. With `--with-parent` it ends when its standard input closes, so it never outlives the
program that started it, however that one ended.

## On another machine

A Pi on a small machine can use a pi-speech elsewhere. Take [the file for that
machine](https://github.com/badlogic/pi-roam-voice/tree/release/bin), and start it there:

```sh
export VOICE_TOKEN=$(openssl rand -hex 32); echo "$VOICE_TOKEN"   # the Pi needs it
HOST=0.0.0.0 PORT=8000 ./pi-speech-linux-x64 serve --download --data ~/.cache/pi-speech
curl http://127.0.0.1:8000/health   # {"ok":true,"server":"pi-speech","version":"0.2.0","api":1}
```

Then, in the Pi: Global's Settings → Speech service → On another machine, with its address and that token.

- **Put https before it** when anything but a network you trust lies between the two: the token and what people say pass
  as they are. With Caddy: `voice.example.com { reverse_proxy 127.0.0.1:8000 }`, and leave `HOST` out.
- `--download` fetches the models at the first start, 1.1 GB; until they are there the Pi says so.
- Keep it running with what that machine has for it: a systemd unit, launchd, a Windows service.
- After an update of the plugin, replace the file too. The Pi says when it is too old.

## How it stays quick

- **The text is there when you stop.** An utterance ends a whole pause after its last word (0.8 s and a quarter more). Where it will be cut
  is known as soon as the silence begins, so it is decoded in the first 0.2 s of the pause and the text goes out the
  moment the pause is over. It is used only when the utterance has exactly the samples that were decoded.
- **No cold start from swap.** Idle for 10 minutes (`VOICE_IDLE_S`) it frees the models, so nothing of them can be
  swapped out. A connection loads them again before anybody has spoken, and while someone is connected a tiny run every
  two minutes keeps them in memory.

- **Its own arithmetic.** The models run on kernels of this program's own (`crates/engine`), for AVX2, AVX-VNNI,
  AVX-512, NEON and ARM's dot product, chosen when it starts, on all cores that nobody else is using.
- **Most of the voice in 8 bits**, where the processor multiplies bytes fast (AVX-VNNI, AVX-512 VNNI, ARM's dot product):
  about twice as fast as at full precision and 230 MB smaller, with the same words and timing. Elsewhere full precision,
  which is as fast or faster there. `PI_SPEECH_VOICE_PRECISION=full` or `8bit` decides it by hand.

Medians on an Intel i9-13900 (8 fast and 16 slow cores), for sentences of 1.9, 6.9 and 17.5 s, over this API:

| | |
| --- | --- |
| first audio | 38 / 73 / 151 ms |
| the whole sentence | 42 / 88 / 194 ms |
| the text, after the pause that ends an utterance | 0 ms |
| both models from a cold disk | 1.1 s |
| memory | 1.0 GB |

## How well it hears

The recognizer computes what NVIDIA's model computes: the same features (NeMo's), its weights in 8 bits with a scale for
each 32. Wrong words on recordings of [FLEURS](https://huggingface.co/datasets/google/fleurs) not used while building it
(17,531 words), sound straight to the recognizer; NVIDIA's model at 16 bits in transcribe.cpp beside it:

| | pi-speech | NVIDIA's model |
| --- | --- | --- |
| English, German | 5.8 %, 4.7 % | 5.4 %, 4.8 % |
| French, Spanish, Italian, Polish | 4.5 %, 3.5 %, 1.8 %, 8.7 % | 4.4 %, 3.6 %, 1.9 %, 9.3 % |
| noise 10 dB below the voice: English, German | 9.5 %, 14.4 % | 9.9 %, 14.6 % |
| 30 dB quieter: English, German | 14.1 %, 5.8 % | 13.8 %, 5.7 % |

Cut out by the detector from a stream with the noise of rooms and household machines, the voice at -25 to -60 dB of full
scale and 5 to 30 dB above the noise: 8.8 % of 17,748 words wrong, 8.5 % without a detector. Of what was said in four
meetings, recorded by a microphone on the table, it passes on 96 % of the words. Sounds that are no speech start it a
few times an hour (instrumental music, dishes, a dog) or some 70 times (somebody coughing all along); singing, a
television and people talking nearby count as speech.

## API

Every request needs `Authorization: Bearer $VOICE_TOKEN`, but `GET /health`.

| | |
| --- | --- |
| `GET /health` | `{"ok": true, "server": "pi-speech", "version", "api"}`, without the token. `api` counts up when an older client would no longer do |
| `GET /voices` | the engine, its voices (`supertonic-F1`, the default, to `supertonic-M5`) and languages; `heard`: the languages TinyASR hears |
| `POST /speak` | `{"text", "voice"?, "engine"?, "speed"?, "language"?}` to `audio/wav`, 44.1 kHz mono; `speed` 0.5 to 2 (1.05); at most 2000 characters |
| `WS /speak/stream` | the same requests in order, streamed while they are made; can be cancelled |
| `WS /listen[?silence=]` | 16 kHz mono PCM16 in; `speech_start`, `speech_end`, `final` out |
| `WS /room[?silence=]` | a voice room: one owner whose speech everyone hears, microphones relayed, interim texts |
| `GET /models` | `{"state": "missing" \| "downloading" \| "ready" \| "failed", "done", "total", "error"}`, bytes |
| `POST /models/download` | starts the download (`202`, then as `GET /models`) |

**`hear`**, to `/listen` and `/room`: `{"type": "hear", "language"}`, one of `heard`'s ids, for this connection's
microphone from the next utterance on; `null`: Parakeet, the default, which finds out among its 25 languages. The answer,
`hear {language}`, comes once the recognizer is loaded, its pack downloaded first when it is missing; what is said
meanwhile waits for it. An utterance that can't be decoded gets `error {code: "recognizer_failed"}` and an empty `final`.

Without models `/listen` and `/room` answer 503 `{"code": "not_ready"}` and `/speak` fails with a message.

**`/speak/stream`.** Client: `{"type": "speak", "id", "text", …}`, `{"type": "cancel", "id"?}` (no id: all). Server:
`ready`; per request `start {id, engine, voice, language, sampleRate}`, binary chunks (1 byte: the id's length; the id;
PCM16LE), then `done {id, cancelled, firstChunkMs, ms, audioMs}` or `error {id?, error}`. Ids: `[A-Za-z0-9_-]{1,64}`.

**`/listen`.** Client: binary microphone frames; `{"type": "reset"}`; `{"type": "vad", "silence"}`: the pause that ends an
utterance, 0.3 to 2 s, from the next one on. Server: `ready {sampleRate, silence}`, `speech_start`, `speech_end`,
`final {text, ms}`, `vad {silence}`, `error`. An utterance keeps 750 ms before the detected speech, and ends by itself
when no audio came for the pause and 0.3 s more.

**`/room`.** Who connects is said by headers the caller sets, trusted because of the token: `X-Room`
(`p2-[A-Za-z0-9_-]{3,160}`), `X-Participant-Id`, `X-Participant-Name` (percent-encoded), `X-Participant-Role` (`owner` or
`guest`).

- Client: microphone frames (at most 16000 bytes, in real time and 2 s ahead), `reset`, `vad` as above; the owner also
  `config {voice?, engine?, speed?, language?}`, `speak {id, text}` (an id is said once, whoever repeats it), `cancel {id?}`.
- Server: `welcome {room, you, members, tts, current, micSampleRate, limits}`, `member_joined`, `member_updated`,
  `member_left`, `config`, `speak_ack {id, duplicate}`, `tts_start`, `tts_done {id, cancelled}`, `tts_error`,
  `talking {participant, on}`; to the one who speaks `speech_start`, `interim {text, ms}` (the words so far, every 0.4 s
  over the first 6 s), `speech_end`, `final`; `error {code, message, id?}`.
- Binary: `kind u8, n u8, id, a zero when 2 + n is odd, PCM16LE`. Kind 1: the agent's speech, `id` the utterance. Kind 2: a
  person's microphone at 16 kHz, `id` the participant; never to their own connections.
- Closes: 1008 a microphone faster than real time for 10 s; 1009 a frame over 64 KB; 1013 too slow (4 MB waiting, or
  nothing taken for 10 s), or full.

Settings from the environment: `VOICE_VAD_THRESHOLD` (0.5), `VOICE_VAD_SILENCE` (0.8), `VOICE_VAD_MIN_SPEECH` (0.15),
`VOICE_VAD_PREROLL_MS` (750), `VOICE_INTERIM_MS` (400; 0: none), `VOICE_INTERIM_MAX_S` (6), `VOICE_ROOM_MAX_ROOMS`,
`_CONNECTIONS`, `_TOTAL_CONNECTIONS`, `_PUBLISHERS`, `_PENDING`, `_BACKLOG_BYTES`, `VOICE_ROOM_HUMAN_QUEUE_S`,
`VOICE_ROOM_SEND_TIMEOUT_S`.

## Code

- `crates/engine`: the models, Supertonic's from ONNX files (`onnx.rs`), Parakeet's from a GGUF file (`gguf.rs`); `tiny.rs`: TinyASR's
  languages and packs. The server knows `src/lib.rs` only: say a sentence, transcribe samples.
- `crates/tinyasr`: TinyASR's own source, unchanged ([VENDORED.md](crates/tinyasr/VENDORED.md)).
- `crates/server`: everything else. `segmenter.rs` cuts utterances, `vad.rs` hears speech, `speech.rs` loads, unloads and
  decodes ahead, `rooms.rs`, `listen.rs`, `stream.rs` and `api.rs` serve, `socket.rs` is one client's queue, `models.rs`
  downloads.

```sh
cargo test --release                                                                # no models needed
PI_SPEECH_MODELS=~/.cache/pi-speech cargo test --release -- --include-ignored        # with the voices and the recognizer
VOICE_TOKEN=secret node tests/client.mjs http://127.0.0.1:8000                      # the whole API, against any server of it
```

`crates/server/tests/fixtures/*.py` made the fixtures: the sentence splits of Supertone's own helper, the detector's
probabilities in ONNX Runtime, and the utterances sherpa-onnx's rules make of them, which these must equal to the sample.

## Building

`cargo build --release` for this machine; it needs Rust and a C compiler (for `ring`, the download's TLS). The output goes
to `../node_modules/.cache/pi-speech`, where a Pi that has the plugin's folder as a source doesn't watch it.

`scripts/cross.sh` builds all six systems on one Linux machine into the plugin's `bin/`, with zig. What people get is
built by `.github/workflows/speech.yml` instead, on machines of each kind, tried there, and put into the plugin's package
(`npm run package`, `scripts/package.mjs`). [TRYING.md](TRYING.md): how to try a file on a Mac or a Windows PC.

After a change of dependencies: `node scripts/notices.mjs` (the crates' licences, `../licenses/rust-crates.txt`).

## Licences

The models' and the crates': [../THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md). A change of the models' source in
`crates/engine/src/models.rs` changes that file too.
