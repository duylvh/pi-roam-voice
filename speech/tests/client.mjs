// The whole API as a client sees it, against any server that speaks it: `VOICE_TOKEN=... node tests/client.mjs <url>`.
// `--record <file>` keeps what was heard, to compare. Needs Node 22 or newer, nothing else.
import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { connect } from "node:net";

const [url, flag, file] = process.argv.slice(2);
const token = process.env.VOICE_TOKEN;
const headers = { Authorization: `Bearer ${token}` };
const RATE = 16_000;
const record = {};
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

/** A WebSocket whose messages are awaited one after another by what they are. */
class Client {
	messages = [];
	#wake = () => {};
	constructor(path, extra = {}) {
		this.socket = new WebSocket(url.replace(/^http/, "ws") + path, { headers: { ...headers, ...extra } });
		this.socket.binaryType = "arraybuffer";
		this.closed = new Promise((done) => this.socket.addEventListener("close", (event) => done(event)));
		this.socket.addEventListener("message", ({ data }) => {
			this.messages.push(
				typeof data === "string"
					? { ...JSON.parse(data), at: performance.now() }
					: { type: "binary", data: new Uint8Array(data), at: performance.now() },
			);
			this.#wake();
		});
		this.socket.addEventListener("close", () => {
			this.over = true;
			this.#wake();
		});
		this.socket.addEventListener("error", () => {});
	}
	/** Takes the first message of `type`, leaving those before it. */
	async pick(type, limit = 60_000) {
		const end = performance.now() + limit;
		while (!this.messages.some((message) => message.type === type)) {
			assert.ok(
				performance.now() < end && !this.over,
				`no ${type}; got ${JSON.stringify(this.messages.map((m) => m.type))}`,
			);
			await sleep(5);
		}
		return this.messages.splice(
			this.messages.findIndex((message) => message.type === type),
			1,
		)[0];
	}
	/** Takes the first message of `type` that `also` holds for, and all before it. */
	async until(type, also = () => true, limit = 60_000) {
		const end = performance.now() + limit;
		for (;;) {
			const index = this.messages.findIndex((message) => message.type === type && also(message));
			if (index >= 0) return this.messages.splice(0, index + 1).at(-1);
			const left = end - performance.now();
			assert.ok(
				left > 0 && !this.over,
				`no ${type}; got ${JSON.stringify(this.messages.map((m) => m.type))}${this.over ? " (closed)" : ""}`,
			);
			await Promise.race([
				new Promise((done) => {
					this.#wake = done;
				}),
				sleep(left),
			]);
		}
	}
	send(message) {
		this.socket.send(message instanceof Uint8Array ? message : JSON.stringify(message));
	}
	close() {
		this.socket.close();
		return this.closed;
	}
}
const room = (id, pid, role, name = pid) =>
	new Client("/room", {
		"X-Room": id,
		"X-Participant-Id": pid,
		"X-Participant-Role": role,
		"X-Participant-Name": encodeURIComponent(name),
	});

async function speak(body) {
	const answer = await fetch(`${url}/speak`, {
		method: "POST",
		headers: { ...headers, "Content-Type": "application/json" },
		body: JSON.stringify(body),
	});
	return { status: answer.status, headers: answer.headers, data: new Uint8Array(await answer.arrayBuffer()) };
}

/** `text` said by the server, as 16 kHz PCM16. */
async function said(text, voice = "supertonic-M1", language = "en") {
	const wav = (await speak({ text, voice, language })).data;
	const view = new DataView(wav.buffer);
	const rate = view.getUint32(24, true);
	const samples = (wav.length - 44) / 2;
	const out = new Int16Array(Math.floor((samples * RATE) / rate));
	for (let n = 0; n < out.length; n++) out[n] = view.getInt16(44 + 2 * Math.floor((n * rate) / RATE), true);
	return out;
}
const quiet = (seconds) => new Int16Array(Math.round(seconds * RATE)).map(() => Math.round((Math.random() - 0.5) * 20));
const joined = (...parts) => {
	const out = new Int16Array(parts.reduce((n, p) => n + p.length, 0));
	let at = 0;
	for (const p of parts) {
		out.set(p, at);
		at += p.length;
	}
	return out;
};
/** Sends `audio` in 100 ms frames at `speed` times real time, from now on. */
async function talk(client, audio, speed = 1) {
	const start = performance.now();
	for (let at = 0, n = 0; at < audio.length; at += 1600, n++) {
		client.send(new Uint8Array(audio.slice(at, at + 1600).buffer));
		await sleep(Math.max(0, start + ((n + 1) * 100) / speed - performance.now()));
	}
}
/** Whether `text` is about what was said: a voice sounds different every time, and is misheard now and then. */
const like = (text, expected) => {
	const heard = words(text).split(" ");
	const all = expected.split(" ");
	return all.filter((word) => heard.includes(word)).length * 2 >= all.length;
};
const words = (text) =>
	text
		.toLowerCase()
		.replace(/[^a-z ]/g, "")
		.trim();

const tests = {
	async health() {
		const health = await (await fetch(`${url}/health`)).json();
		assert.deepEqual([health.ok, health.server, health.api], [true, "pi-speech", 1]);
		assert.match(health.version, /^\d+\.\d+\.\d+$/);
		assert.equal((await fetch(`${url}/voices`)).status, 401);
		assert.equal((await fetch(`${url}/voices`, { headers: { Authorization: "Bearer no" } })).status, 401);
	},
	async voices() {
		const voices = await (await fetch(`${url}/voices`, { headers })).json();
		assert.deepEqual(voices.default, { engine: "supertonic", voice: "supertonic-F1", language: "en" });
		record.voices = voices.engines.find((engine) => engine.id === "supertonic");
		assert.equal(record.voices.voices.length, 10);
		assert.equal(record.voices.voices[0].id, "supertonic-F1");
		assert.equal(record.voices.languages.length, 31);
	},
	async speak() {
		const { status, headers: answer, data } = await speak({ text: "Hello there. How are you?" });
		assert.equal(status, 200);
		assert.equal(answer.get("content-type"), "audio/wav");
		assert.equal(answer.get("x-voice"), "supertonic-F1");
		const view = new DataView(data.buffer);
		assert.equal(view.getUint32(24, true), 44_100);
		assert.equal(view.getUint32(40, true), data.length - 44);
		record.speakBytes = data.length;
		for (const [body, error] of [
			[{ text: " " }, "invalid text"],
			[{ text: "x".repeat(2001) }, "invalid text"],
			[{ text: "a", voice: "supertonic-Z9" }, "unknown voice supertonic-Z9"],
			[{ text: "a", engine: "nope" }, "unknown engine nope"],
			[{ text: "a", speed: 3 }, "invalid speed"],
			[{ text: "a", language: "xx" }, "unknown language xx for engine supertonic"],
			[{ text: "a", speed: "fast" }, "invalid speed"],
			[{}, "expected {text, engine?, voice?, speed?, language?}"],
		]) {
			const refused = await speak(body);
			assert.equal(refused.status, 400);
			assert.equal(JSON.parse(new TextDecoder().decode(refused.data)).error, error);
		}
	},
	async stream() {
		const client = new Client("/speak/stream");
		await client.until("ready");
		client.send({
			type: "speak",
			id: "one",
			text: "First sentence. Second sentence.",
			voice: "supertonic-F2",
			speed: 1.2,
		});
		client.send({ type: "speak", id: "one", text: "Again." });
		client.send({ type: "speak", id: "two", text: "This one is cancelled before it starts, since it waits." });
		client.send({ type: "cancel", id: "two" });
		client.send({ type: "speak", id: "bad id", text: "No." });
		client.send({ type: "speak", id: "bad", text: "No.", language: "xx" });
		client.send({ type: "what" });
		await sleep(50);
		const seen = [];
		let bytes = 0;
		while (!seen.some((m) => m.type === "done" && m.id === "two")) {
			while (client.messages.length === 0) await sleep(5);
			const message = client.messages.shift();
			if (message.type === "binary") {
				assert.equal(message.data[0], 3);
				assert.equal(new TextDecoder().decode(message.data.slice(1, 4)), "one");
				assert.equal((message.data.length - 4) % 2, 0);
				bytes += message.data.length - 4;
			} else seen.push(message);
		}
		const start = seen.find((m) => m.type === "start");
		assert.deepEqual(
			[start.id, start.engine, start.voice, start.language, start.sampleRate],
			["one", "supertonic", "supertonic-F2", "en", 44_100],
		);
		const done = seen.find((m) => m.type === "done" && m.id === "one");
		assert.equal(done.cancelled, false);
		assert.ok(done.firstChunkMs <= done.ms && Math.abs(done.audioMs - (bytes / 2 / 44_100) * 1000) < 1);
		assert.equal(seen.find((m) => m.type === "done" && m.id === "two").cancelled, true);
		assert.deepEqual(
			seen
				.filter((m) => m.type === "error")
				.map((m) => [m.id, m.error])
				.sort(),
			[
				["bad", "unknown language xx for engine supertonic"],
				["one", "duplicate id"],
				[undefined, "invalid id"],
				[undefined, "expected type speak or cancel"],
			].sort(),
		);
		assert.ok(!seen.some((m) => m.type === "start" && m.id === "two"));
		// Cancelled while it runs: no more of it, and the next one is said.
		client.send({ type: "speak", id: "long", text: "This is said. ".repeat(20) });
		await client.until("binary");
		client.send({ type: "cancel" });
		assert.equal((await client.until("done")).cancelled, true);
		client.send({ type: "speak", id: "next", text: "Next." });
		assert.equal((await client.until("done")).id, "next");
		assert.equal((await client.close()).wasClean, true);
	},
	async listen() {
		assert.equal(
			(
				await fetch(`${url}/listen?silence=9`, {
					headers: {
						...headers,
						Connection: "Upgrade",
						Upgrade: "websocket",
						"Sec-WebSocket-Version": "13",
						"Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
					},
				}).catch(() => ({ status: 400 }))
			).status,
			400,
		);
		const client = new Client("/listen?silence=0.8");
		assert.deepEqual(
			(({ sampleRate, silence }) => [sampleRate, Math.round(silence * 1e6) / 1e6])(await client.until("ready")),
			[RATE, 0.8],
		);
		client.send({ type: "vad", silence: 5 });
		assert.equal((await client.until("error")).code, "invalid_config");
		client.send({ type: "vad", silence: 1.2 });
		assert.equal((await client.until("vad")).silence, 1.2);
		client.send({ type: "vad", silence: 0.8 });
		await client.until("vad");
		const audio = joined(
			quiet(0.5),
			await said("Open the settings page."),
			quiet(1.4),
			await said("Then pick a voice."),
			quiet(1.5),
		);
		const talking = talk(client, audio);
		const finals = [];
		for (let turn = 0; turn < 2; turn++) {
			// A slow machine still decodes the first when the second begins.
			await client.pick("speech_start");
			const end = await client.pick("speech_end");
			const final = await client.pick("final");
			finals.push({ text: final.text, ms: Math.round(final.at - end.at) });
		}
		await talking;
		record.listen = finals;
		assert.ok(
			like(finals[0].text, "open the settings page") && like(finals[1].text, "then pick a voice"),
			JSON.stringify(finals),
		);
		// A microphone muted in the middle of an utterance: it ends all the same.
		await talk(client, joined(quiet(0.3), await said("Please run the tests again.")));
		await client.until("speech_start");
		const stalled = (await client.until("final", undefined, 5_000)).text;
		assert.ok(like(stalled, "please run the tests again"), stalled);
		// Reset in the middle: the utterance is over, without a text.
		const again = await said("Never mind, forget all of this please.");
		await talk(client, joined(quiet(0.3), again.slice(0, again.length / 2)));
		await client.until("speech_start");
		client.send({ type: "reset" });
		await client.until("speech_end");
		await sleep(1500);
		assert.ok(!client.messages.some((message) => message.type === "final"));
		await client.close();
	},
	async rooms() {
		const refused = new Client("/room", { "X-Room": "nope", "X-Participant-Id": "a", "X-Participant-Role": "owner" });
		assert.equal((await refused.closed).code, 1006);
		const id = `p2-test-${process.pid}`;
		const owner = room(id, "anna", "owner", "Änna");
		const welcome = await owner.until("welcome");
		assert.deepEqual(welcome.you, {
			id: "anna",
			name: "Änna",
			role: "owner",
			connections: 1,
			connectionId: welcome.you.connectionId,
		});
		assert.deepEqual(welcome.tts, { engine: "supertonic", voice: "supertonic-F1", speed: null, language: "en" });
		assert.equal(welcome.current, null);
		record.limits = welcome.limits;
		const tab = room(id, "anna", "owner", "Änna");
		await tab.until("welcome");
		assert.equal((await owner.until("member_updated")).member.connections, 2);
		const guest = room(id, "ben", "guest");
		assert.equal((await guest.until("welcome")).members.length, 2);
		assert.equal((await owner.until("member_joined")).member.id, "ben");
		guest.send({ type: "speak", id: "g", text: "No." });
		assert.deepEqual((({ code, id }) => [code, id])(await guest.until("error")), ["forbidden", "g"]);
		owner.send({ type: "config", voice: "supertonic-M2", speed: 1.1, language: "de" });
		assert.deepEqual((({ at, ...rest }) => rest)(await guest.until("config")), {
			type: "config",
			engine: "supertonic",
			voice: "supertonic-M2",
			speed: 1.1,
			language: "de",
		});
		owner.send({ type: "config", language: "en" });
		assert.equal((await guest.until("config")).voice, "supertonic-M2");
		owner.send({ type: "config", voice: "kokoro-none" });
		assert.equal((await owner.until("error")).code, "invalid_config");
		// Said once to everyone; a repeat is a duplicate.
		owner.send({ type: "speak", id: "u1", text: "Hello everyone. This is said once." });
		assert.equal((await owner.pick("speak_ack")).duplicate, false);
		tab.send({ type: "speak", id: "u1", text: "Hello everyone. This is said once." });
		assert.equal((await tab.pick("speak_ack")).duplicate, true);
		const heard = await Promise.all(
			[owner, tab, guest].map(async (client) => {
				await client.until("tts_start");
				let pcm = 0;
				for (;;) {
					const message = (await client.until("binary", undefined, 20_000).catch(() => null)) ?? {};
					const { data } = message;
					assert.deepEqual([data[0], data[1], new TextDecoder().decode(data.slice(2, 4))], [1, 2, "u1"]);
					pcm += data.length - 4;
					while (client.messages.length === 0) await sleep(5);
					if (client.messages[0].type === "tts_done") return pcm;
				}
			}),
		);
		assert.ok(heard[0] > 44_100 && heard.every((bytes) => bytes === heard[0]));
		// Cancel: the running and the waiting one.
		owner.send({ type: "speak", id: "u2", text: "This goes on for a while. ".repeat(10) });
		owner.send({ type: "speak", id: "u3", text: "This waits." });
		await owner.until("binary");
		owner.send({ type: "cancel" });
		const cancelled = [await owner.until("tts_done"), await owner.until("tts_done")];
		assert.deepEqual(cancelled.map((m) => [m.id, m.cancelled]).sort(), [
			["u2", true],
			["u3", true],
		]);
		for (const [message, code] of [
			[{ type: "speak", id: "", text: "x" }, "invalid_id"],
			[{ type: "speak", id: "x", text: "" }, "invalid_text"],
			[{ type: "dance" }, "invalid_message"],
			[[1], "invalid_json"],
		]) {
			owner.send(message);
			assert.equal((await owner.until("error")).code, code);
		}
		// The owner talks: words early, the text at the end, the audio to the guest and not to the own tab; while the
		// agent speaks too.
		tab.messages.length = 0;
		guest.messages.length = 0;
		owner.send({ type: "speak", id: "u4", text: "The agent talks at the same time. It has a lot to say." });
		const sentence = await said(
			"Wait, use the other file instead of this one, the one that I showed you yesterday in the evening.",
		);
		const talking = talk(owner, joined(quiet(0.5), sentence, quiet(1.5)));
		await owner.until("speech_start");
		const interim = await owner.until("interim");
		const end = await owner.until("speech_end");
		const final = await owner.until("final");
		await talking;
		record.room = { text: final.text, ms: Math.round(final.at - end.at), interim: interim.text };
		assert.ok(
			like(
				final.text,
				"wait use the other file instead of this one the one that i showed you yesterday in the evening",
			),
			final.text,
		);
		assert.ok(guest.messages.some((m) => m.type === "talking" && m.participant === "anna" && m.on));
		const relayed = guest.messages.filter((m) => m.type === "binary" && m.data[0] === 2);
		assert.ok(relayed.length > 10 && new TextDecoder().decode(relayed[0].data.slice(2, 6)) === "anna");
		assert.ok(!tab.messages.some((m) => m.type === "binary" && m.data[0] === 2));
		await sleep(300);
		assert.ok(!owner.messages.some((m) => m.type === "interim"), "no interim after the final");
		// Bad and too fast microphones.
		guest.send(new Uint8Array(3));
		assert.equal((await guest.until("error")).code, "invalid_frame");
		for (let n = 0; n < 130; n++) guest.send(new Uint8Array(3200));
		assert.equal((await guest.until("error")).code, "mic_rate");
		assert.equal((await guest.closed).code, 1008);
		assert.equal((await owner.until("member_left")).member.id, "ben");
		await tab.close();
		assert.equal((await owner.until("member_updated")).member.connections, 1);
		const large = room(id, "carl", "guest");
		await large.until("welcome");
		large.send(new Uint8Array(70_000));
		assert.equal((await large.closed).code, 1009);
		await owner.close();
		// A new room of the same name starts anew.
		const fresh = room(id, "anna", "owner");
		assert.equal((await fresh.until("welcome")).tts.voice, "supertonic-F1");
		await fresh.close();
	},
};
/** A chosen language: TinyASR, its pack downloaded when it is missing; and Parakeet again without one. */
tests.hear = async () => {
	const { heard } = await (await fetch(`${url}/voices`, { headers })).json();
	assert.ok(heard.some(({ id }) => id === "vi"));
	const client = room(`p2-hear-${process.pid}`, "anna", "owner");
	await client.pick("welcome");
	client.send({ type: "hear", language: "xx" });
	assert.equal((await client.pick("error")).code, "invalid_config");
	client.send({ type: "hear", language: "vi" });
	assert.equal((await client.pick("hear", 300_000)).language, "vi");
	await talk(client, joined(quiet(0.5), await said("Hôm nay trời rất đẹp.", "supertonic-F1", "vi"), quiet(2)));
	record.heard = (await client.pick("final")).text;
	assert.match(record.heard.normalize("NFC").toLowerCase(), /hôm nay|trời|đẹp/);
	client.send({ type: "hear", language: null });
	assert.equal((await client.pick("hear")).language, null);
	await talk(client, joined(quiet(0.5), await said("Open the settings page."), quiet(2)));
	const { text } = await client.pick("final");
	assert.ok(like(text, "open the settings page"), text);
	await client.close();
};
/** A listener that takes nothing is closed, and the room goes on for the others. */
tests.stalled = async () => {
	const id = `p2-stalled-${process.pid}`;
	const { hostname, port } = new URL(url);
	const stuck = connect({ host: hostname, port: Number(port) });
	const head = {
		...headers,
		Host: "x",
		Upgrade: "websocket",
		Connection: "Upgrade",
		"Sec-WebSocket-Version": "13",
		"Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
		"X-Room": id,
		"X-Participant-Id": "stuck",
		"X-Participant-Role": "guest",
	};
	stuck.on("error", () => {});
	stuck.pause();
	stuck.write(
		`GET /room HTTP/1.1\r\n${Object.entries(head)
			.map(([name, value]) => `${name}: ${value}\r\n`)
			.join("")}\r\n`,
	);
	await sleep(300);
	const owner = room(id, "anna", "owner");
	assert.equal((await owner.until("welcome")).members.length, 2);
	// Until the system's own buffers are full, and the room's.
	for (let n = 0; n < 32; n++)
		owner.send({
			type: "speak",
			id: `s${n}`,
			text: "This sentence fills the buffers of somebody who takes nothing. ".repeat(20),
		});
	assert.equal((await owner.until("member_left", undefined, 240_000)).member.id, "stuck");
	owner.send({ type: "cancel" });
	owner.send({ type: "speak", id: "after", text: "Still here." });
	await owner.until("tts_done", (message) => message.id === "after" && !message.cancelled);
	stuck.destroy();
	await owner.close();
};
/** Qwen, where the machine can: downloaded, then both of its own voices heard by the recognizer. `QWEN=1`. */
if (process.env.QWEN)
	tests.qwen = async () => {
		const ask = async (path, options) => (await fetch(url + path, { headers, ...options })).json();
		await ask("/models/download", { method: "POST", body: JSON.stringify({ parts: ["qwen"] }) });
		let qwen;
		do {
			await sleep(1000);
			qwen = (await ask("/models")).parts.qwen;
		} while (qwen.state === "downloading" || qwen.state === "checking");
		console.log(`     ${JSON.stringify(qwen)}`);
		if (qwen.state === "slow") await ask("/models/qwen/accept", { method: "POST" });
		else assert.equal(qwen.state, "ready", qwen.error);
		for (const [language, text] of [
			["en", "Good morning. The build is green, and all the tests have passed."],
			["de", "Guten Morgen. Der Test ist fertig, und alles hat funktioniert."],
		]) {
			const { status, data } = await speak({ text, voice: `qwen-pipi-${language}`, language });
			assert.equal(status, 200);
			// The recognizer takes no less than 5 s: a pause after it.
			const wav = new Uint8Array(44 + Math.max(data.length - 44, 6 * 48_000));
			wav.set(data);
			new DataView(wav.buffer).setUint32(40, wav.length - 44, true);
			const heard = (await ask("/transcribe", { method: "POST", body: wav })).text;
			console.log(`     ${language}: ${JSON.stringify(heard)}`);
			const spoken = (all) =>
				all
					.toLowerCase()
					.replace(/[^a-zäöüß ]/g, "")
					.split(" ");
			const said = spoken(heard);
			const missed = spoken(text).filter((word) => !said.includes(word));
			assert.ok(missed.length <= 2, `not heard: ${missed}`);
		}
	};
let failed = 0;
for (const [name, test] of Object.entries(tests)) {
	const start = performance.now();
	try {
		await test();
		console.log(`ok   ${name} (${Math.round(performance.now() - start)} ms)`);
	} catch (error) {
		failed++;
		console.log(`FAIL ${name}: ${error.stack}`);
	}
}
console.log(JSON.stringify({ listen: record.listen, room: record.room, speakBytes: record.speakBytes }));
if (flag === "--record") writeFileSync(file, JSON.stringify(record, null, 1));
process.exit(failed ? 1 : 0);
