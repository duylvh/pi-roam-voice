// Voice mode's own pieces without a server: the person's room name and the commands the bridge passes, the service's
// `/voices` read, a choice against the service's offer, the prompt section a person's switch turns on (its language),
// and the microphone's refusals in words.

import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { isCommand, logOf, roomOf } from "../bridge.ts";
import { adopted, DEFAULT_SPEED, heardOf, languagesOf, modelOf, offerOf, resolved, speakingOf } from "../choice.ts";
import { downloadOf } from "../executables.ts";
import { executableName } from "../own-process.ts";
import { writeLog } from "../page-log.ts";
import { chosen, isBusy, isUsable, NO_PARTS, partsOf, presentIn, together } from "../parts.ts";
import { saidOf } from "../read-aloud.ts";
import { base64Of, isPlain, spoken, wavOf } from "../recording.ts";
import { setupOf, voicesOf, whereOf } from "../speech.ts";
import { microphoneError } from "../voice/engine.ts";
import { Interruption, isEcho, meaningful } from "../voice/interruption.ts";
import { isStopCommand } from "../voice/speech-text.ts";
import { setVoice, VOICE_PROMPT, voicePrompt, voiceSection } from "../worker.ts";
import { FAKE_VOICES } from "./fake-speech.ts";

describe("the bridge", () => {
	it("gives each person a room of their own per conversation, in the service's pattern", () => {
		const a = roomOf("s-1", "1", "ann");
		assert.match(a, /^p2-[A-Za-z0-9_-]{3,160}$/);
		assert.equal(a, roomOf("s-1", "1", "ann"));
		assert.notEqual(a, roomOf("s-1", "1", "leo"));
		assert.notEqual(a, roomOf("s-1", "2", "ann"));
	});

	it("passes the room's commands only, a sentence no longer than the service takes", () => {
		for (const command of [
			{ type: "reset" },
			{ type: "vad", silence: 0.8 },
			{ type: "config", voice: "supertonic-F1", speed: 1 },
			{ type: "speak", id: "a-0", text: "Hello." },
			{ type: "cancel" },
			{ type: "hear", language: "vi" },
		])
			assert.ok(isCommand(JSON.stringify(command)), command.type);
		assert.equal(isCommand(JSON.stringify({ type: "speak", id: "a-0", text: "x".repeat(2001) })), false);
		assert.equal(isCommand(JSON.stringify({ type: "join" })), false);
		assert.equal(isCommand("not json"), false);
		assert.equal(isCommand("null"), false);
	});

	it("keeps the page's log lines to itself", () => {
		const line = JSON.stringify({ type: "log", client: "abc", events: [{ t: 0, message: "sent" }] });
		assert.equal(isCommand(line), false);
		assert.ok(writeLog("5c8a78d5-f196", logOf(line)));
		assert.equal(logOf(JSON.stringify({ type: "reset" })), undefined);
		assert.equal(writeLog("5c8a78d5-f196", { events: "none" }), false);
	});
});

describe("the service's voices", () => {
	it("hears a chosen language while the server has it, else as before", () => {
		const voices = voicesOf(FAKE_VOICES);
		assert.deepEqual(
			["vi", "xx", null].map((heard) => heardOf(voices, heard)),
			["vi", undefined, undefined],
		);
		// A pi-speech with Parakeet only, or not answered yet.
		const { heard: _, ...older } = FAKE_VOICES;
		assert.equal(voicesOf(older)?.heard, undefined);
		assert.equal(heardOf(voicesOf(older), "vi"), undefined);
		assert.equal(heardOf(null, "vi"), undefined);
	});

	it("stops at a Vietnamese stop phrase, not at a sentence with one in it", () => {
		for (const text of ["Dừng lại.", "Dừng lại".normalize("NFD"), "Thôi!", "Huỷ đi", "Stop."])
			assert.ok(isStopCommand(text), text);
		for (const text of ["Dừng lại ở dòng mười.", "Thôi được, làm tiếp đi."]) assert.ok(!isStopCommand(text), text);
	});

	it("takes a word of one character for one where the script has such", () => {
		for (const text of ["是。", "네.", "हाँ", "không"]) assert.ok(meaningful(text), text);
		for (const text of ["", "a.", "я", "Hmm."]) assert.ok(!meaningful(text), text);
	});

	it("reads /voices, and nothing of another shape", () => {
		const voices = voicesOf(FAKE_VOICES);
		assert.deepEqual(
			voices?.voices.map((voice) => voice.id),
			["supertonic-F1", "supertonic-M1"],
		);
		assert.equal(voices?.languages.length, 2);
		assert.deepEqual([voices?.defaultVoice, voices?.defaultLanguage], ["supertonic-F1", "en"]);
		for (const other of [null, { nothing: true }, { engines: [] }, { engines: [{ voices: [] }], default: {} }])
			assert.equal(voicesOf(other), null);
	});

	it("give a person the Pi's voice in their own language and speed; the first voice until one is chosen", () => {
		const voices = voicesOf(FAKE_VOICES);
		const own = { speed: 1.2, language: "de" };
		assert.deepEqual(resolved(voices, null, own), { voice: "supertonic-F1", ...own });
		const speaker = { model: "supertonic", supertonic: "supertonic-M1", qwen: "" } as const;
		assert.deepEqual(resolved(voices, speaker, own), { voice: "supertonic-M1", ...own });
		assert.equal(resolved(voices, { ...speaker, supertonic: "supertonic-gone" }, own).voice, "supertonic-F1");
		assert.equal(resolved(voices, speaker, { ...own, language: "xx" }).language, "en");
		assert.deepEqual(resolved(null, speaker, own), { voice: "supertonic-M1", ...own });
		assert.deepEqual(
			languagesOf(offerOf(voices, "supertonic")).map((language) => language.id),
			["en", "de"],
		);
	});

	it("keep the speed and language of a person who once had a voice of their own; the voice itself counts for nobody", () => {
		const old = { engine: "kokoro", voice: "kokoro-af_heart", speed: 1.3, language: "de" };
		assert.deepEqual(speakingOf(null, old), { speed: 1.3, language: "de" });
		assert.deepEqual(speakingOf({ speed: 1 }, old), { speed: 1 });
		assert.deepEqual(speakingOf(null, null), { speed: DEFAULT_SPEED });
	});
});

describe("Qwen", () => {
	const [quick, qwen] = FAKE_VOICES.engines;
	const one = { id: "qwen-1a", name: "Me", made: true, language: "" };
	const two = { id: "qwen-2b", name: "Oma", made: true, language: "de" };
	const offered = (state: string, voices = [one, two], supertonic = "ready") =>
		voicesOf({
			...FAKE_VOICES,
			engines: [
				{ ...quick, state: supertonic },
				{ ...qwen, state, voices },
			],
		});
	const speaker = { model: "qwen", supertonic: "supertonic-M1", qwen: "qwen-2b" } as const;
	const own = { speed: 1.2, language: "de" };

	it("speaks once it is chosen, can be used and has a voice; else Supertonic does, in its own voice", () => {
		assert.equal(resolved(offered("ready"), speaker, own).voice, "qwen-2b");
		assert.equal(resolved(offered("ready"), { ...speaker, qwen: "" }, own).voice, "qwen-1a", "its first");
		assert.equal(resolved(offered("slow"), speaker, own).voice, "supertonic-M1");
		assert.equal(resolved(offered("ready", []), speaker, own).voice, "supertonic-M1");
		assert.equal(resolved(offered("ready"), { ...speaker, model: "supertonic" }, own).voice, "supertonic-M1");
	});

	it("speaks alone where Supertonic isn't there; without a voice nobody does", () => {
		const alone = offered("ready", [one], "missing");
		assert.deepEqual([alone?.voices, alone?.defaultVoice], [[], ""]);
		assert.equal(modelOf(alone, null), "qwen");
		assert.equal(resolved(alone, null, own).voice, "qwen-1a");
		assert.equal(resolved(offered("ready", [], "missing"), null, own).voice, "");
	});

	it("makes the voice of who manages the Pi everyone's, where nobody chose yet", () => {
		const old = { engine: "supertonic", voice: "supertonic-M1", ...own };
		assert.deepEqual(adopted(offered("ready"), null, old), { model: "supertonic", voice: "supertonic-M1" });
		assert.deepEqual(adopted(offered("ready"), null, { ...old, engine: "qwen", voice: "qwen-2b" }), {
			model: "qwen",
			voice: "qwen-2b",
		});
		for (const nothing of [
			adopted(offered("ready"), speaker, old),
			adopted(offered("ready"), null, null),
			adopted(offered("ready"), null, { ...old, voice: "supertonic-gone" }),
			adopted(null, null, old),
		])
			assert.equal(nothing, undefined);
	});

	it("takes a WAV file of one channel, whatever was picked", () => {
		const wav = wavOf(new Float32Array([0.25, -1, 1]));
		const view = new DataView(wav.buffer);
		assert.equal(Buffer.from(wav.subarray(0, 4)).toString(), "RIFF");
		assert.deepEqual([view.getUint16(22, true), view.getUint32(24, true), view.getUint32(40, true)], [1, 24000, 6]);
		assert.deepEqual(
			[44, 46, 48].map((at) => view.getInt16(at, true)),
			[8192, -32768, 32767],
		);
		// One that is like this already goes as it was picked.
		const listed = new Uint8Array([
			...wav.subarray(0, 12),
			...Buffer.from("LIST\x03\0\0\0abc\0"),
			...wav.subarray(12),
		]);
		assert.ok(isPlain(wav) && isPlain(listed));
		const stereo = wav.slice();
		stereo[22] = 2;
		for (const other of [stereo, wav.subarray(0, 20), Buffer.from("ID3 something else entirely, an MP3")])
			assert.equal(isPlain(new Uint8Array(other)), false);
		const long = new Uint8Array(100_000).map((_, n) => n % 251);
		assert.equal(base64Of(long), Buffer.from(long).toString("base64"));
	});
});

describe("a recording for a voice", () => {
	/** Speech (loud) and silence by turns, in seconds, at 1 kHz. */
	const sound = (...lengths: number[]) =>
		Float32Array.from(
			lengths.flatMap((seconds, n) => new Array<number>(seconds * 1000).fill(n % 2 === 1 ? 0.3 : 0.0005)),
		);
	const cut = (samples: Float32Array) => {
		const { start, end } = spoken(samples, 1000);
		return [start / 1000, end / 1000];
	};

	it("is cut close to its first and last sound", () => {
		assert.deepEqual(cut(sound(2, 8, 3)), [1.955, 10.045]);
		assert.deepEqual(cut(sound(0, 8, 0.02)), [0, 8.02], "nothing is made up");
		assert.deepEqual(cut(sound(1, 4, 1, 4, 1)), [0.955, 10.045], "a pause within stays");
		assert.deepEqual(cut(sound(5)), [0, 0]);
	});

	it("is cut at its last pause before 15 s where it is longer than half a minute", () => {
		assert.deepEqual(cut(sound(0, 6, 1, 5, 1, 40)), [0, 12.045]);
		assert.deepEqual(cut(sound(0, 40)), [0, 15.065], "none there: at 15 s");
	});

	it("says what was read, unless something else was said", () => {
		const read = "Guten Morgen! Ich habe gerade Kaffee gemacht, und die Sonne scheint.";
		assert.equal(saidOf(read, "Guten morgen ich habe grade Kaffee gemacht und die Sonne scheint"), read);
		assert.equal(saidOf(read, ""), read);
		assert.equal(saidOf(read, "Heute lese ich etwas ganz anderes vor."), "Heute lese ich etwas ganz anderes vor.");
		assert.equal(saidOf("早上好！我刚煮好咖啡。", "早上好我刚煮好咖啡"), "早上好！我刚煮好咖啡。");
	});
});

describe("the downloads", () => {
	const part = (state: string, done = 0) => ({ state, done, total: 100, error: null });
	const parts = (parakeet: string, supertonic: string, qwen: string) =>
		partsOf({ parts: { parakeet: part(parakeet, 100), supertonic: part(supertonic, 50), qwen: part(qwen) } });

	it("are read by part; an older server has the first two as one, and no Qwen", () => {
		const read = partsOf({ parts: { parakeet: part("ready"), qwen: { ...part("slow"), speed: { factor: 1.4 } } } });
		assert.deepEqual([read.parakeet.state, read.supertonic.state, read.qwen.factor], ["ready", "none", 1.4]);
		const old = partsOf({ state: "ready", done: 7, total: 7, error: null });
		assert.deepEqual([old.parakeet.total, old.supertonic.state, old.qwen.state], [7, "ready", "none"]);
		for (const other of [null, {}, { state: "new" }, "x"]) assert.deepEqual(partsOf(other), NO_PARTS);
	});

	it("make voice mode usable with the recognizer and one engine, whatever still comes", () => {
		assert.ok(isUsable(parts("ready", "ready", "downloading")) && isUsable(parts("ready", "missing", "slow")));
		assert.ok(!isUsable(parts("downloading", "ready", "ready")) && !isUsable(parts("ready", "missing", "checking")));
		assert.ok(isBusy(parts("ready", "ready", "checking")) && !isBusy(parts("ready", "failed", "missing")));
	});

	it("bring the recognizer along, never without an engine", () => {
		assert.deepEqual(chosen(["qwen"]), ["parakeet", "qwen"]);
		assert.deepEqual(chosen(["qwen", "supertonic", "parakeet"]), ["parakeet", "supertonic", "qwen"]);
		assert.deepEqual(chosen(["parakeet"]), []);
		const now = parts("ready", "downloading", "missing");
		assert.deepEqual(presentIn(now), ["parakeet", "supertonic"]);
		assert.deepEqual(together(now, presentIn(now)), { done: 150, total: 200, problem: null });
	});
});

describe("the prompt section", () => {
	it("is on while anyone's voice mode is on in the conversation, in the language of the last to switch on", () => {
		assert.equal(voiceSection("7"), undefined);
		setVoice("7", "person:ann", true, "en");
		assert.equal(voiceSection("7"), VOICE_PROMPT);
		assert.equal(voiceSection("8"), undefined, "another conversation");
		setVoice("7", "person:leo", true, "de");
		assert.match(voiceSection("7") ?? "", /Speak German: reply in German/);
		setVoice("7", "person:leo", false);
		assert.equal(voiceSection("7"), VOICE_PROMPT);
		setVoice("7", "person:ann", false);
		assert.equal(voiceSection("7"), undefined);
		assert.equal(voicePrompt("en-GB"), VOICE_PROMPT);
		assert.equal(voicePrompt(undefined), VOICE_PROMPT);
	});
});

describe("the microphone's refusals", () => {
	it("says what to do", () => {
		const denied = new Error("Permission denied");
		denied.name = "NotAllowedError";
		assert.match(microphoneError(denied), /allow it for this site/);
		const busy = new Error("busy");
		busy.name = "NotReadableError";
		assert.match(microphoneError(busy), /in use/);
	});
});

describe("the agent's echo", () => {
	const said = [
		"Okay, I'll stay quiet until there's news.",
		"The voice subagent is still publishing. I'll tell you when the voice subagent's report comes.",
	];

	it("takes the agent's speech heard back for its echo, as recognition hears it", () => {
		assert.ok(isEcho("Okay, I'll stay quiet until there's news.", said));
		// Recognition splits a compound and misses a word.
		assert.ok(isEcho("voice sub agents report.", said));
		assert.ok(isEcho("The voice sub agent is still public.", said));
	});

	it("keeps the speaker's own words, and short replies even in the agent's words", () => {
		assert.equal(isEcho("No, publish it to my account instead.", said), false);
		assert.equal(isEcho("okay stop", said), false);
		assert.equal(isEcho("Stay quiet", said), false);
	});

	it("drops an echo whose transcript arrives just after the speech ended, and one that overlapped it", () => {
		let now = 0;
		let speaking = true;
		let echoing = true;
		const did: string[] = [];
		const interruption = new Interruption({
			state: () => ({ busy: true, speaking, echoing, chatMode: false, agentName: undefined, said: () => said }),
			cutSpeech: () => did.push("cut"),
			stopRun: () => did.push("stop"),
			dropStream: () => {},
			release: () => {},
			log: () => {},
			now: () => now,
		});
		// It starts while the agent speaks; its final comes after the speech stopped, within the tail.
		interruption.speechStart();
		speaking = false;
		now = 1000;
		assert.deepEqual(interruption.final("The voice sub agent is still public."), { text: undefined, stopped: false });
		// Long after: an utterance that never overlapped the speech is the person's, whatever its words.
		echoing = false;
		interruption.speechStart();
		assert.equal(
			interruption.final("Okay, I'll stay quiet until there's news.").text,
			"Okay, I'll stay quiet until there's news.",
		);
		// Only the person's message stopped the run (as any message while the agent works); the echo did nothing.
		assert.deepEqual(did, ["stop"]);
	});
});

describe("the speech server's files a source install fetches", () => {
	it("are named for every system, each at a commit, by length and sha256", () => {
		const systems = ["linux", "darwin", "win32"].flatMap((platform) =>
			["x64", "arm64"].map((arch) => executableName(platform, arch)!),
		);
		for (const name of systems) {
			const { url, size, sha256 } = downloadOf(name)!;
			assert.match(
				url,
				/^https:\/\/raw\.githubusercontent\.com\/duylvh\/pi-roam-voice\/[0-9a-f]{40}\/bin\/pi-speech-/,
			);
			assert.ok(url.endsWith(name) && size > 1e6, name);
			assert.match(sha256, /^[0-9a-f]{64}$/);
		}
		assert.equal(downloadOf("pi-speech-plan9-x64"), undefined);
	});
});

describe("how far voice mode is set up", () => {
	const off = { supported: true, phase: "off", done: 0, total: 0, problem: null } as const;

	it("runs where it was chosen; else here, unless an address was set before", () => {
		const url = [{ url: "https://voice.example.com" }];
		assert.deepEqual(whereOf([], [], [], true), { own: true, asked: false });
		assert.deepEqual(whereOf([], [], [], false), { own: false, asked: false });
		assert.deepEqual(whereOf([], [], url, true), { own: false, asked: false });
		assert.deepEqual(whereOf([{ on: false }], [{ here: true }], url, true), { own: true, asked: false });
		// It ran here before the licence was asked for.
		assert.deepEqual(whereOf([{ on: true }], [], url, true), { own: true, asked: true });
	});

	it("goes from unasked over the download to ready", () => {
		const here = { own: true, asked: true };
		const state = (...args: Parameters<typeof setupOf>) => setupOf(...args).state;
		assert.equal(state({ own: true, asked: false }, off, false), "unasked");
		assert.equal(state(here, off, false), "starting");
		assert.deepEqual(setupOf(here, { ...off, phase: "downloading", done: 366e6, total: 1070e6 }, false), {
			state: "downloading",
			percent: 34,
			total: 1070e6,
			problem: null,
		});
		assert.equal(setupOf(here, { ...off, phase: "downloading" }, false).percent, 0);
		assert.equal(
			setupOf(here, { ...off, phase: "failed", problem: "no space left" }, false).problem,
			"no space left",
		);
		assert.equal(state(here, { ...off, phase: "ready" }, true), "ready");
		assert.equal(state({ own: false, asked: false }, off, false), "elsewhere");
	});
});
