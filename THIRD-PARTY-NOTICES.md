# Third-party notices

The plugin and its speech server are under the [MIT licence](LICENSE). It covers none of what follows, which keeps its own
licences.

The plugin's own speech server (`bin/pi-speech-*`, source in `speech/`) uses the models and software below. The large
models are not part of this package: the server downloads them from Hugging Face once an admin has chosen them; DuplexTurn Nano
comes with Parakeet. It converts them only in memory (most of
Supertonic to 8 bits, on processors fast at that).

## Supertonic 3: the voices

© Supertone Inc. The model, its voices and what is made from them are under the **BigScience Open RAIL-M License**
(18 August 2022), whole in [licenses/supertonic-3-OpenRAIL-M.txt](licenses/supertonic-3-OpenRAIL-M.txt). Taken from
[Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3), commit `3cadd1ee6394adea1bd021217a0e650ede09a323`.

**Changed by this program, in memory only:** where the processor is fast at it, most of the model's numbers are rounded to
8 bits when it is loaded; elsewhere it is used at the precision it comes in. Its files stay as they were downloaded, and
no changed file is written or passed on. The rounded model is under the same licence and the same restrictions. Whoever
does pass a changed file on must say in it that it was changed (paragraph 4.c) and give this licence with it (4.b).

It may be used commercially and for free. **It is subject to the use restrictions of its paragraph 5 and Attachment A,
and whoever uses these voices, or passes the model on, must keep to them and pass them on.** In short, not: against the
law; to harm or exploit minors or others; to spread falsehoods meant to harm; to defame or harass; to imitate a person
without their consent; to discriminate; to decide automatically about somebody's rights; to give medical advice or
interpret medical results; for law enforcement, justice, immigration or asylum; and not to publish what it says without
saying that a machine made it. The licence's own words count, not this summary.

## Qwen3-TTS 1.7B Base: the voices of Qwen

"[Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)" by the Qwen team, © 2026 Alibaba Cloud, under
the Apache License 2.0, whole in [licenses/qwen3-tts-Apache-2.0.txt](licenses/qwen3-tts-Apache-2.0.txt). **Changed:** its weights
rounded, most of them to 4 bits, and stored in a format of `speech/crates/qwen`'s, from Qwen's commit
`fd4b254389122332181a7c3db7f27e918eec64e3`; taken from
[badlogicgames/Qwen3-TTS-12Hz-1.7B-Base-CPU-Q4](https://huggingface.co/badlogicgames/Qwen3-TTS-12Hz-1.7B-Base-CPU-Q4), commit
`b571cb302ab28e79dc6caf120653bcc3862066e6`, whose NOTICE says it too. It comes as it is, without warranties. Neither the Qwen
team nor Alibaba Cloud endorses this plugin. It speaks as somebody in a recording: use your own voice, or one whose owner
agreed, and say that a machine speaks where its speech is published.

## Pipi: a voice for Qwen

The voice "Pipi" (`speech/crates/server/assets/voices/pipi-de.json` and `pipi-en.json`, inside the executables) was made by Mario Zechner with
[ElevenLabs](https://elevenlabs.io), and is shared by him. The file holds what Qwen3-TTS needs of ten seconds of it in German
and ten in English, and the words said in them, not the recordings.

## Female 1 to 5 and Male 1 to 5: ten voices for Qwen

These voices (`speech/crates/server/assets/voices/premade.bin`, inside the executables) were made with Supertonic 3 by
Supertone Inc.: its ten voices said some ten seconds in each of nine languages, and the noise between the words was taken out of the
recordings. The file holds what Qwen3-TTS needs of that, and
the words said, not the recordings. The use restrictions of Supertonic 3's licence, BigScience Open RAIL-M (section III and
Attachment A, whole in [licenses/supertonic-3-OpenRAIL-M.txt](licenses/supertonic-3-OpenRAIL-M.txt)), apply to these voices too:
whoever uses or passes them on has to keep to them and pass them on. Among them: no harm to minors, no
impersonating others, no discrimination, no medical advice, and saying that a machine speaks where the speech is published.

## Parakeet TDT 0.6B v3: speech to text

"[Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)" by NVIDIA Corporation, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: converted
to the GGUF format and quantized to 8 bits by [handy-computer](https://huggingface.co/handy-computer) for
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), from NVIDIA's commit `6d590f7`; taken from
[handy-computer/parakeet-tdt-0.6b-v3-gguf](https://huggingface.co/handy-computer/parakeet-tdt-0.6b-v3-gguf), commit
`d8d8c32cb2017c57e5307767343e97870f8a7f53`. It comes as it is, without warranties (section 5 of the licence).
NVIDIA does not endorse this plugin.

## DuplexTurn Nano: whether somebody has finished speaking

[DuplexTurn](https://github.com/rittim/DuplexTurn) Nano v2.1, Apache 2.0, from
[neilonix88/DuplexTurn](https://huggingface.co/neilonix88/DuplexTurn), commit `9083f0c1e10cd5409970276155f318883be490cc`; downloaded
with the recognizer, unchanged. Built on OpenAI's Whisper base (MIT). Its makers name their training data, and the terms some of it came
with, in their [notices](https://github.com/rittim/DuplexTurn/blob/main/THIRD_PARTY_NOTICES.md). "Developed using Basis
Conversations 1500, published by Basis".

## TinyASR: speech to text in a chosen language

By Dmytro Karaush and Telegram, under the Apache License 2.0:
[licenses/tinyasr-Apache-2.0.txt](licenses/tinyasr-Apache-2.0.txt). Its [source](https://github.com/dkaraush/tinyasr),
unchanged, commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, is linked into the executables. Its language packs, and the
Silero VAD (MIT) it comes with, are downloaded unchanged from
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), commit
`0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, when somebody first speaks a language. Trained mostly on
[YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY 3.0).

## Silero VAD 6.3: where speech begins and ends

© 2020-present Silero Team, MIT: [licenses/silero-vad-MIT.txt](licenses/silero-vad-MIT.txt). Its weights (from
[silero-vad](https://github.com/snakers4/silero-vad), tag `v6.3`), stored here as plain numbers, are inside the
executables (`speech/crates/server/assets/silero.bin`).

## Rust crates

Linked into the executables: [licenses/rust-crates.txt](licenses/rust-crates.txt), each with its licence.

## Text for the voices

How text is prepared for Supertonic and split into sentences follows Supertone's
[supertonic](https://github.com/supertone-inc/supertonic) (MIT, © 2025 Supertone Inc.).
