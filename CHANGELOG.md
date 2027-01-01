## [0.4.0-tinyasr.1]

The original's 0.3.0 and 0.4.0 (below), with TinyASR in voice mode, in dictation and on the start page.

### Added

- Vietnamese stop phrases: "dừng lại", "ngừng lại", "thôi", "im lặng", "hủy" and the like stop the agent, as "stop" does.

### Changed

- The English and German words that say somebody goes on ("and", "the") count only where one of these may be spoken.

### Fixed

- Language you speak is saved: the server refused it ("Couldn't save your preference").

## [0.4.0] - 2026-12-31

### Added

- **Dictation**, beside voice mode: tap the microphone with the lines of text. What you say is sent as your message, nothing is
  read aloud, and the agent answers in writing. The waveform is voice mode, as before. While either is on, the orb shows it
  and ends it, and the microphone mutes and unmutes.
- **Both on the start page, too**: your first words make the session, and it goes on there.
- **Smart end of speech**, in Global's Settings → Speech service: what you say is sent when you sound finished, not while you
  only think. **Fixed pause** stays the default. Your settings → Voice keep a pause for each. A small model (21 MB) hears
  the end; it comes with speech recognition, by itself where that is there already.
- **Ten more voices for Qwen**, Female 1 to 5 and Male 1 to 5, each in German, English, Spanish, French, Italian, Portuguese,
  Russian, Japanese and Korean. The list shows one language at a time. The use restrictions of Supertonic's licence apply to them.
- **A place's own Speech service**: a project, a session or a game lab can speak with a model and a voice of its own. In the
  place's Settings → Speech service, tap **Override here**. Until you choose, it speaks as Global does. Downloads and where the
  speech server runs stay in Global.
- **Speech for other plugins**: their server code finds the Speech service of a place and opens voice rooms with it
  (`contract.server.ts`).

### Changed

- Voice mode and dictation stay on when the plugin is updated or the page is loaded again: they go on by themselves, with the
  rest of the answer that was being read.
- What you break off in the middle ("No, I think um") waits for up to 10 seconds of silence, and goes with what you say next.
- You can speak for as long as you like. After 30 seconds any short breath used to send what you had said so far.
- When two people listen to Qwen at once, their answers take turns, and whoever hears nothing yet comes first. Supertonic doesn't
  wait for Qwen, and both stay loaded while both are in use.
- Speech starts sooner where it comes fast and evenly.
- On a laptop's battery Qwen uses fewer processor cores for what it makes ahead, where the machine is fast enough for that.
- Qwen's engine is faster on Macs with an Apple chip. The model and Pipi stay the same.
- The server's log says why each thing you said was sent, never what it was, and who deleted a voice.

### Fixed

- Qwen's speech is clean: the browser added a low noise to it as long as it spoke, and quiet parts were lifted.
- The agent's own first words ("Sure.", "Okay."), heard back from a loudspeaker, are no longer taken for yours.
- Coughs and throat clearing are seldom sent as "Yeah." or "Okay." any more, and seldom interrupt an answer.
- Whoever interrupts the agent is no longer cut off sooner than otherwise, and the microphone hears what you say right after a
  message was sent.

## [0.3.0]

### Added

- **Qwen**, a second speech model beside Supertonic: Qwen3-TTS 1.7B on the CPU, on fast PCs with an Intel or AMD processor
  and on Macs with an Apple chip. It sounds warmer. It comes with two voices, Pipi (EN) and Pipi (DE).
- **Add a voice** for Qwen: record yourself in the browser, reading a short text aloud, or choose a file. What is said in it
  is filled in.
- **One list of downloads**, at the first tap on the microphone and in Global's Settings → Speech service: tick speech
  recognition, Supertonic and Qwen, and download them in one go. Later, single models are added and removed there.

### Changed

- **The model and the voice are the whole Pi's**, chosen in Global's Settings → Speech service. Your settings → Voice keeps
  the language, the speed and the pause. The voice an admin had chosen for themselves becomes the Pi's.
- Speech that comes too slowly, on a busy machine, pauses between sentences or words instead of within them. Speech that
  comes fast starts up to 0.4 s earlier.
- The server's log says who downloaded or removed a model.

## [0.2.1-tinyasr.1]

### Added

- **Language you speak** (Your settings → Voice): speech in a chosen language is heard by TinyASR, 78 languages and
  scripts, Vietnamese, Chinese, Japanese and Arabic among them. A language's pack, about 35 MB, is downloaded the first time
  it is spoken. Automatic, the default, stays Parakeet.

### Fixed

- An utterance the speech server fails to decode no longer holds back every message after it.
- A one-character answer in a script without capitals ("是", "네") is sent, not taken for noise.

## [0.2.1]

### Fixed

- Installed from `https://github.com/badlogic/pi-roam-voice`, the plugin runs its speech server on this machine: the
  executable for the system comes with the download that starts once the voices' licence is accepted.

## [0.2.0]

### Added

- The plugin's own speech server, `pi-speech`, for Linux, macOS and Windows. The Pi runs it on its machine: no address, no
  token, no domain. After an install, the first tap on the microphone shows an admin what is downloaded (1.1 GB) and
  the voices' licence to accept; the download goes on in the background, and voice mode starts by itself once it is done.
  The Speech service's Settings have the same button. On a fast PC it starts to speak in 40 to 150 ms, and the text is there the moment you stop.
- **Remove downloaded models** in the Speech service's Settings frees the 1.1 GB; the next tap on a microphone sets voice
  mode up again.
- It can run on another machine instead: give its address and token. The Pi says when what answers there is no
  `pi-speech`, too old, or not ready.
- Agents that are Admin of Global can choose it (`badlogic__voice__speech__configure`'s `own`); a person accepts the
  licence.
- Speech service tools: the agents' tools over the speech service (`read`, `configure`, `drop`) come from a set, as Pi
  Roam's own do. A place switches single tools off, sets them differently or takes them out (Settings → Things → Agent
  tools).
- The MIT licence, and `THIRD-PARTY-NOTICES.md`: the licences of the voices (Supertonic 3, OpenRAIL-M, whose use
  restrictions bind whoever uses them), the recognizer (Parakeet, CC BY 4.0) and the libraries.

### Changed

- **Only `pi-speech` works.** An address of another speech service (sts-server) no longer does: choose On this machine, or
  run `pi-speech` there.
- Its voices are Supertonic's. A saved Kokoro or Pocket voice falls back to the default voice.
- Needs Pi Roam 1.12. The tools' names stay; in a closed place (Inherit things off) agents no longer have them until
  somebody lets the set in there.
- An agent disables the Speech service at a place only as Admin. People notice nothing.

## [0.1.0]

### Added

- Voice mode in every session's composer: speech to the agent, its answers read aloud, barge-in and "stop", a
  prompt section asking for spoken answers while it is on.
- The Speech service, seeded in Global, its token in Secrets (set in its Settings or dropped from a shell).
- Each person's voice, speed, language and pause in Your settings → Voice.
