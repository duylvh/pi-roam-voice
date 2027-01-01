// The agent's first words heard back through the speaker: never a message, never an interruption, while a person who
// talks over them is heard. Through the real barge-in detector, a simulated echo path (delay, attenuation) and the
// real decision; only the recognizer is played.
import assert from "node:assert/strict";
import { describe, it, type TestContext } from "node:test";
import { BargeInDetector } from "../voice/barge-in.ts";
import { Interruption, isShortEcho, type Sounded, UNFINISHED_MS } from "../voice/interruption.ts";

const RATE = 48_000;
const FRAME = 1024;

/** A page at `now`, where `answer` began to sound at 10 s. */
function page(answer: string[]) {
	let now = 10_000;
	let at = 10_000;
	const sounded: Sounded[] = answer.map((text) => {
		const from = at;
		at += (text.length / 14) * 1000;
		return { text, from, to: at };
	});
	const done: string[] = [];
	const state = { busy: false, speaking: true };
	const interruption = new Interruption({
		state: () => ({
			...state,
			echoing: true,
			chatMode: false,
			agentName: undefined,
			said: () => answer,
			sounded: () => sounded,
		}),
		cutSpeech: () => done.push("cut"),
		stopRun: () => done.push("stop"),
		dropStream: () => done.push("drop"),
		release: () => {},
		log: () => {},
		now: () => now,
	});
	return {
		done,
		/** Somebody or something is heard from `start` to `end` (ms into the answer) as `text`: what would be sent. */
		hear(text: string, start: number, end: number) {
			now = 10_000 + start;
			interruption.speechStart();
			now = 10_000 + Math.min(end, start + 400);
			interruption.interim(text);
			now = 10_000 + end;
			return interruption.final(text).text;
		},
	};
}

describe("the first words of an answer, heard back", () => {
	for (const [answer, heard] of [
		[["Hi.", "What shall we do?"], "Hi."],
		[["Okay.", "I will look at it."], "Okay."],
		[["Sure, here I am."], "Sure."],
		[["Sure, here I am."], "Sure, here I am."],
		[["You're right.", "That was my own voice."], "You're right."],
		[["You’re right.", "That was my own voice."], "You're right."],
		[["Alles klar, ich schaue nach."], "Alles klar."],
		[["Genau.", "So machen wir das."], "Genau."],
		[["Absolutely, I will start now."], "Absolutly."],
	] as const) {
		it(`"${heard}" of "${answer.join(" ")}" is dropped at any delay`, () => {
			for (const delay of [50, 150, 300, 600]) {
				const { done, hear } = page([...answer]);
				assert.equal(hear(heard, delay + 200, delay + 1300), undefined, `${delay} ms`);
				assert.deepEqual(done, [], `${delay} ms`);
			}
		});
	}

	it("a person who talks over them is heard at once", () => {
		for (const text of [
			"Stop.",
			"Wait.",
			"No.",
			"Nein, warte.",
			"Okay, stop.",
			"Okay, but use the other file.",
			"Sure, but not here.",
			"What?",
		]) {
			const { done, hear } = page(["Okay, sure.", "I will take the first file and send it."]);
			assert.equal(hear(text, 300, 1200), text, text);
			assert.deepEqual(done, ["cut"], text);
		}
	});

	it("the same word at another moment is the person's", () => {
		const answer = [
			"Okay.",
			"I will look at the build now and tell you what I find in the log.",
			"It may take a while.",
		];
		assert.equal(page(answer).hear("Okay.", 4500, 5400), "Okay.", "long after it was said");
		const sounded: Sounded[] = [{ text: "Shall I do it?", from: 0, to: 1000 }];
		assert.equal(isShortEcho("Yes.", sounded, 900, 1800), false);
		assert.equal(isShortEcho("do it", sounded, 900, 1800), true, "its last words, just heard");
		assert.equal(isShortEcho("do it", sounded, 4000, 5000), false, "the person's answer to it");
	});
});

describe("the microphone at the start of the agent's speech", () => {
	/** Speech-like sound: syllables of noise through a slow filter, at `rms`. */
	const speech = (seconds: number, rms: number, seed: number) => {
		const out = new Float32Array(seconds * RATE);
		let state = seed;
		let low = 0;
		for (let n = 0; n < out.length; n++) {
			state = (state * 1103515245 + 12345) % 2147483648;
			low += (state / 1073741824 - 1 - low) * 0.15;
			out[n] = low * Math.max(0.05, Math.sin((n / RATE) * Math.PI * 8) ** 2);
		}
		const now = Math.sqrt(out.reduce((sum, x) => sum + x * x, 0) / out.length);
		return out.map((x) => (x * rms) / now);
	};
	/** Plays `played` with its echo in the microphone and maybe a person; the second of the first trigger. */
	const listen = (delayMs: number, decibels: number, person?: { from: number; rms: number }) => {
		const detector = new BargeInDetector(16_000);
		const played = speech(3, 0.12, 7);
		const voice = person ? speech(2, person.rms, 99) : undefined;
		const gain = 10 ** (decibels / 20);
		const hiss = speech(4, 0.0006, 5);
		const lag = Math.round((delayMs / 1000) * RATE);
		for (let at = 0; at < RATE; at += FRAME) {
			const quiet = hiss.slice(at, at + FRAME);
			detector.observeMic(quiet, RATE, new Int16Array(341), "listening", false);
		}
		for (let at = 0; at + FRAME <= played.length; at += FRAME) {
			detector.handlePlaybackAudio(played.slice(at, at + FRAME), RATE);
			const input = new Float32Array(FRAME);
			for (let n = 0; n < FRAME; n++) {
				const said = person ? (voice?.[at + n - person.from * RATE] ?? 0) : 0;
				input[n] = (played[at + n - lag] ?? 0) * gain + (hiss[at + n] ?? 0) + said;
			}
			if (detector.observeMic(input, RATE, new Int16Array(341), "speaking", true).triggered) return at / RATE;
		}
		return undefined;
	};

	it("does not open for the echo, whatever its delay and loudness", () => {
		for (const delay of [50, 100, 200, 300, 500])
			for (const decibels of [-10, -15, -20, -30])
				assert.equal(listen(delay, decibels), undefined, `${delay} ms, ${decibels} dB`);
	});

	it("opens for a person in the first second, and for a quieter one after it", () => {
		for (const delay of [50, 200, 300]) {
			const near = listen(delay, -20, { from: 0.3, rms: 0.09 });
			assert.ok(near !== undefined && near < 0.9, `close by, ${delay} ms: ${near}`);
			const far = listen(delay, -20, { from: 1.2, rms: 0.03 });
			assert.ok(far !== undefined && far > 1 && far < 2, `further away, ${delay} ms: ${far}`);
		}
	});
});

describe("a piece in the middle of something", () => {
	const setup = (context: TestContext) => {
		context.mock.timers.enable({ apis: ["setTimeout", "Date"] });
		const released: { text: string; stopped: boolean }[] = [];
		const interruption = new Interruption({
			state: () => ({ busy: false, speaking: false, chatMode: false, agentName: undefined, said: () => [] }),
			cutSpeech: () => {},
			stopRun: () => {},
			dropStream: () => {},
			release: (held) => released.push(held),
			log: () => {},
		});
		const say = (text: string, unfinished?: boolean, silence?: number) => {
			interruption.speechStart();
			return interruption.final(text, unfinished, silence).text;
		};
		return { interruption, released, say, wait: (ms: number) => context.mock.timers.tick(ms) };
	};

	it("waits for the rest and is sent with it", (context) => {
		const { interruption, released, say, wait } = setup(context);
		assert.equal(say("But", true, 2.25), undefined);
		wait(UNFINISHED_MS - 2250 - 100);
		interruption.speechStart();
		wait(30_000);
		assert.deepEqual(released, [], "the rest is being said");
		assert.equal(interruption.final("it also hears coughs.", false, 0.42).text, "But it also hears coughs.");
		wait(30_000);
		assert.deepEqual(released, []);
	});

	it("goes alone after 10 s of silence in all, whatever pause ended it", (context) => {
		const { released, say, wait } = setup(context);
		for (const silence of [1.06, 2.27]) {
			say("Und dann", true, silence);
			wait(10_000 - silence * 1000 - 5);
			assert.deepEqual(released.splice(0), [], `${silence}`);
			wait(10);
			assert.deepEqual(released.splice(0), [{ text: "Und dann", stopped: false }], `${silence}`);
		}
	});

	it("goes on waiting after a noise, no longer than before", (context) => {
		const { released, say, wait } = setup(context);
		say("I want the", true, 1);
		wait(4000);
		assert.equal(say("", false, 1.06), undefined);
		wait(3000);
		assert.equal(say("Hmm.", false, 1.06), undefined);
		wait(1900);
		assert.deepEqual(released, []);
		assert.equal(say("other file.", false, 0.4), "I want the other file.");
		say("I want the", true, 1);
		wait(8000);
		say("", false, 1.06);
		wait(1100);
		assert.deepEqual(released, [{ text: "I want the", stopped: false }]);
	});

	it("adds up over several pieces, each with its own wait", (context) => {
		const { released, say, wait } = setup(context);
		assert.equal(say("Okay, so", true, 2.27), undefined);
		wait(7000);
		assert.equal(say("I think um", true, 2.27), undefined);
		wait(7000);
		assert.deepEqual(released, []);
		assert.equal(say("we leave it.", false, 0.4), "Okay, so I think um we leave it.");
	});

	it("is given up by a stop, which nothing holds", (context) => {
		const { released, say, wait } = setup(context);
		say("Okay, so", true, 1);
		assert.equal(say("Stop.", true, 1), "Stop.");
		wait(30_000);
		assert.deepEqual(released, []);
	});
});
