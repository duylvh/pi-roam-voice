# pi-speech

Speech to text and text to speech on this machine, as one executable: no Python, no libraries, no GPU. The voice plugin
(the folder above) ships it for six systems and runs it.

- **Speech to text:** Silero VAD 6.3 and Parakeet TDT 0.6B v3 (25 European languages).
- **Or, for a chosen language:** TinyASR by Telegram (78 languages and scripts). A language's pack, 29 to 38 MB, is
  downloaded when somebody first speaks it.
- **Text to speech:** Supertonic 3 (10 voices, 31 languages); Qwen3-TTS 1.7B Base (voices made of recordings, 10
  languages; AVX2 or an Apple chip).
- **Models** are downloaded once into a data folder, about 1.1 GB, and 2.0 GB for Qwen where it is asked for, each file checked against its SHA-256; a download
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
- **It can hear that you have finished** (off unless asked for: `turn` below, or `VOICE_TURN_END=1`). From 0.2 s of silence on, a
  small model (DuplexTurn Nano, 21 MB) says every 0.1 s how much what was said sounds finished. Sure: the text goes out at
  once. Unsure: after about a second, as without it. Clearly in the middle of something: only after the whole pause
  asked for, which is then the longest wait; 2 s suit it. Nothing is computed while somebody speaks. The model comes with
  the recognizer; where that was there before, it is fetched when the server starts. As long as it does not answer (it is
  missing, loading, broken or too slow), the fixed pause decides, 0.8 s or what `fixed` says; then it takes over by itself.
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

**Qwen3-TTS** says what waits in one go, up to 3 sentences or 320 characters: they sound better together, and each go costs
a new start. In a room, sentences that come while it is heard gather until 2 s of speech are left (or two and a half
times what the last start took), or until a go is full; it never works more than 12 s ahead. While something is heard, up to 4 full goes are made
together, which is a third less work. The same text sounds the
same each time. A cancel ends it within a frame of 80 ms or a layer of the start. Medians there, on 4 of the fast cores, with
a recording of 10 s:

| | |
| --- | --- |
| first audio | 330 to 520 ms |
| computing for a second of speech | 0.46 s |
| the model from the page cache | 0.1 s |
| memory with the recognizer | 2.1 GB, 1.1 GB of it the mapped file; 3 GB for a moment while a voice is made of 23 s |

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

## When it takes you for finished

LiveKit's [eot-bench](https://github.com/livekit/eot-bench) data (real calls, CC BY 4.0; 400 turns in each language), through
this server's detector. Cut: pauses in the middle of a turn (0.2 s and longer) in which it was sent. The settings were chosen on
these recordings, so expect a little less.

| | German: cut, of those over 0.8 s, wait (median, slowest tenth) | English |
| --- | --- | --- |
| a pause of 0.8 s | 6.3 %, 48 %, 1.03 s, 1.09 s | 10.2 %, 60 %, 1.03 s, 1.08 s |
| `turn`, 2 s at most | 4.9 %, 28 %, 0.74 s, 1.14 s | 6.9 %, 35 %, 0.66 s, 1.09 s |

A steady noise 15 dB below the voice (a fan) makes it less sure. There it cuts German speakers more often than the pause alone
does: 7.1 % of the pauses against 4.7 %.
The model was made for 14 languages, of which the recognizer knows German, English, Spanish, French, Italian, Dutch and Portuguese.

**The words have a say** while `turn` is on: after "and", "the", "Und dann" (`cues.rs`, German and English) it waits the longest pause,
whatever the model hears.

**In the middle of something.** An utterance that a pause ended, with `turn` or without, has `unfinished: true` in its `final` when
the model was less than 0.3 sure that it was finished (0.2 for a word alone), or when its words end open. `silence` says how many
seconds ago the last word was. The voice plugin's page sends such a piece only after 10 s of silence in all, or with what follows. Of
pauses of a second and more in real calls the model knows 42 to 57 %, the words alone 9 to 26 %; it takes 2 to 4 % of true ends for
such pauses.

**However long somebody speaks**, the same pause ends it and one `final` brings all of it. The recognizer takes some 30 s at a time, so
after 10 s it is given what there is at each pause of 0.2 s and more that the speaker goes on after (that text was made at the pause
already), and after 24 s without one, at the quietest moment. Measured on 2.5 to 3 minutes of a book read aloud, in German and in
English, with pauses up to 0.5 s and with none: as many wrong words as when cut elsewhere (German 7.1 and 7.3 % against 6.7 and
6.9 %, old spelling included; English 2.4 % against 2.4 and 2.7 %), none lost or doubled at a seam. Parakeet makes nothing at all of a
recording now and then that begins within a sentence (none of 524 such pieces, but one test clip); the log then says so.

**Coughs are no words.** A cough, a sneeze or a clearing throat often becomes "Yeah." or "Okay.". A text of up to three words is dropped
(its `final` and `interim` are empty) when the recognizer's sureness and the detector's average together are below 1.4
(`VOICE_LEAST_SURE`; 0: never), but never "stop". Measured on throat noises of VocalSound and FSD50K that had become short texts: 7
in 10 dropped. Short answers in real calls (eot-bench): 2 in 100 dropped. Cups, doors, knocks and keys never got as far as a text.

**The log says why** each utterance ended, never what was said: `turn: sent: sounds finished (0.81) after 0.42 s of silence; 2.3 s of
speech, 4 words, recognizer 0.95, voice 0.88`. The `final` carries the same as `why`.

## API

Every request needs `Authorization: Bearer $VOICE_TOKEN`, but `GET /health`.

| | |
| --- | --- |
| `GET /health` | `{"ok": true, "server": "pi-speech", "version", "api"}`, without the token. `api` counts up when an older client would no longer do |
| `GET /voices` | the engines, the first the default: `supertonic` (`supertonic-F1`, the default voice, to `supertonic-M5`) and `qwen` (the voices that come along with their `language`, then those made here, `made: true`), each with its languages, `speeds` (whether `speed` counts) and `state`: only `ready` can speak; `heard`: the languages TinyASR hears |
| `POST /voices` | `{"name", "text", "audio"}` to `{"id", "name", "made"}`: a voice for `qwen` of a recording, a WAV file in base64 of 5 to 30 s, of somebody saying `text` |
| `DELETE /voices/<id>` | deletes a voice made here |
| `POST /transcribe` | a WAV file of 5 to 30 s to `{"text"}` |
| `POST /speak` | `{"text", "voice"?, "engine"?, "speed"?, "language"?}` to `audio/wav`, mono, 44.1 kHz (`qwen`: 24 kHz); `speed` 0.5 to 2 (1.05); at most 2000 characters |
| `WS /speak/stream` | the same requests in order, streamed while they are made; can be cancelled |
| `WS /listen[?silence=][&turn=1][&fixed=]` | 16 kHz mono PCM16 in; `speech_start`, `speech_end`, `final` out |
| `WS /room[?silence=][&turn=1][&fixed=][&quiet=1]` | a voice room: one owner whose speech everyone hears, microphones relayed, interim texts; `quiet`: nothing will be said, so nothing that speaks is loaded |
| `GET /models` | `{"state": "missing" \| "downloading" \| "ready" \| "failed", "done", "total", "error", "parts"}`, bytes; `parts`: the same for `parakeet`, `supertonic` and `qwen`, the first two of which are the whole. Qwen's `state` is also `checking` (tried out), `slow` or `unsupported`, its `speed` `{"factor", "first"}`: seconds of computing for a second of speech, and to the first sound |
| `POST /models/download` | `{"parts"}?` (`parakeet` and `supertonic` without): starts their download (`202`, then as `GET /models`) |
| `DELETE /models/supertonic`, `DELETE /models/qwen` | deletes one; the voices made stay |
| `POST /models/qwen/download` | starts its download; when `slow`, measures again |
| `POST /models/qwen/accept` | uses it although it is `slow` |

**`hear`**, to `/listen` and `/room`: `{"type": "hear", "language"}`, one of `heard`'s ids, for this connection's
microphone from the next utterance on; `null`: Parakeet, the default, which finds out among its 25 languages. The answer,
`hear {language}`, comes once the recognizer is loaded, its pack downloaded first when it is missing; what is said
meanwhile waits for it. An utterance that can't be decoded gets `error {code: "recognizer_failed"}` and an empty `final`.

Without models `/listen` and `/room` answer 503 `{"code": "not_ready"}` and `/speak` fails with a message.

**`/speak/stream`.** Client: `{"type": "speak", "id", "text", …}`, `{"type": "cancel", "id"?}` (no id: all). Server:
`ready`; per request `start {id, engine, voice, language, sampleRate}`, binary chunks (1 byte: the id's length; the id;
PCM16LE), then `done {id, cancelled, firstChunkMs, ms, audioMs}` or `error {id?, error}`. Ids: `[A-Za-z0-9_-]{1,64}`.

**`/listen`.** Client: binary microphone frames; `{"type": "reset"}`; `{"type": "vad", "silence"}`: the pause that ends an
utterance, 0.3 to 2 s, from the next one on; with `turn: true` it is the longest wait, and an utterance ends when it sounds
finished (at once; `false` turns that off), or after `fixed` (0.3 to 2 s; `VOICE_VAD_SILENCE` until said) while the model does not answer. What is left out stays as it was. Server: `ready {sampleRate, silence}`, `speech_start`, `speech_end`,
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
- With a voice of `qwen` several `speak`s may be said in one go: `tts_start` and the audio carry the first one's id, `tts_done`
  comes for each at its end, and a cancel of one ends what is made together. An id `<answer>-<n>` says which answer a
  sentence is of: a voice is told its recording's language, or English or German for an answer surely in that.
- Binary: `kind u8, n u8, id, a zero when 2 + n is odd, PCM16LE`. Kind 1: the agent's speech, `id` the utterance. Kind 2: a
  person's microphone at 16 kHz, `id` the participant; never to their own connections.
- Closes: 1008 a microphone faster than real time for 10 s; 1009 a frame over 64 KB; 1013 too slow (4 MB waiting, or
  nothing taken for 10 s), or full.

Settings from the environment: `VOICE_FOLDER` (`<data>/voices`: the voices made here), `VOICE_SAVE` (`1`: Qwen always spares power,
`0`: never; else on a laptop's battery only), `VOICE_QWEN_SOURCE` (another address with
Qwen's files, checked all the same), `VOICE_VAD_THRESHOLD` (0.5), `VOICE_VAD_SILENCE` (0.8), `VOICE_VAD_MIN_SPEECH` (0.15),
`VOICE_VAD_PREROLL_MS` (750), `VOICE_TURN_END` (1: `turn` for clients that do not say), `VOICE_LEAST_SURE` (1.4), `VOICE_INTERIM_MS` (400; 0: none), `VOICE_INTERIM_MAX_S` (6), `VOICE_ROOM_MAX_ROOMS`,
`_CONNECTIONS`, `_TOTAL_CONNECTIONS`, `_PUBLISHERS`, `_PENDING`, `_BACKLOG_BYTES`, `VOICE_ROOM_HUMAN_QUEUE_S`,
`VOICE_ROOM_SEND_TIMEOUT_S`.

## Code

- `crates/engine`: the models, Supertonic's from ONNX files (`onnx.rs`), Parakeet's from a GGUF file (`gguf.rs`); `tiny.rs`: TinyASR's languages and packs. The server knows `src/lib.rs` only: say a sentence, transcribe samples.
- `crates/tinyasr`: TinyASR's own source, unchanged ([VENDORED.md](crates/tinyasr/VENDORED.md)).
- `crates/qwen`: Qwen3-TTS, a copy of its own repository's library ([its README](crates/qwen/README.md)).
- `crates/server`: everything else. `natural.rs` holds what `qwen` needs: pieces of text, voices, recordings, speed. `segmenter.rs` cuts utterances, `vad.rs` hears speech, `endings.rs` hears its end, `cues.rs` knows what the words say about it, `speech.rs` loads, unloads and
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
