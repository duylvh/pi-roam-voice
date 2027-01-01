// Voice mode end to end on a test server with the plugin, against a stand-in speech service (`fake-speech.ts`): the
// Speech service seeded in Global, its address set by its admin and its token dropped from a shell (single use, kept in
// Secrets only: the store holds a handle); the service's voices for people; a person's voice room bridged to the
// service's `/room` with the identity the server sets (the room the person's own, their id and name, owner), the
// page's text commands filtered and its audio passed, both ways; refused for a reader who may not send to the session's
// agent; a voice's sample and the voice log for a signed-in person, refused without a sign-in.
//
// With `BADLOGIC_VOICE_REAL_URL=<address>` and `BADLOGIC_VOICE_REAL=<file holding VOICE_TOKEN=...>` it also runs the round
// trip against a real pi-speech there: the voices, a sample, a sentence spoken in the room (its audio comes back), and that
// audio sent back as the microphone (its transcript comes back). The token is read from the file and dropped, never
// printed.
// roam-test: heavy (a test server with workers)

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { after, before, describe, it } from "node:test";
import {
	type Ctx,
	BACKGROUND_CONTEXT as context,
	type PiRoamPrincipal,
	type SessionId,
	type SignInId,
	sessionOf,
	until,
	type WorkspaceId,
} from "@earendil-works/pi-roam/v1";
import type { ConversationKey } from "@earendil-works/pi-roam/v1/harness";
import { MyPreferences } from "@earendil-works/pi-roam/v1/preferences";
import { FileVaultKind } from "@earendil-works/pi-roam/v1/secrets";
import { makeWorkspace, OneThing, Things } from "@earendil-works/pi-roam/v1/server";
import { SignIns } from "@earendil-works/pi-roam/v1/server/sign-in";
import { SessionWorkspace } from "@earendil-works/pi-roam/v1/sessions";
import {
	owner as machineOwner,
	type PagePerson,
	person,
	refused,
	type TestServer,
	testServer,
	thingsStore,
	within,
} from "@earendil-works/pi-roam/v1/testing";
import { type SpeechDoor, SpeechDoors } from "../contract.server.ts";
import {
	HeardPreference,
	LOG_PATH,
	LongestPreference,
	PausePreference,
	SAMPLE_PATH,
	SAMPLE_TEXT,
	SpeakerAt,
	SpeakingPreference,
	SpeechKind,
	TRANSCRIPT_PATH,
	VOICE_PATH,
	VoicePreference,
	VoiceService,
} from "../contract.ts";
import { LICENCE, VoiceStore } from "../store.ts";
import { FAKE_WAV, type FakeSpeech, fakeSpeech, OURS, READY } from "./fake-speech.ts";
import { pluginCopy, withFakeServer } from "./plugin-copy.ts";

const TOKEN = "fake-token-123";
const CONVERSATION = "1" as ConversationKey;

let copy: string | undefined;

type Signed = PagePerson & { readonly signIn: SignInId; readonly token: string };

let t: TestServer;
let fake: FakeSpeech;
let pi: WorkspaceId;
let session: SessionId;
let place: WorkspaceId;
let speech: string;
let anna: Signed;
let leo: Signed;

/** `who` with a real sign-in (a single-use address signs in as one; a route takes its token). */
async function signedIn(who: PagePerson): Promise<Signed> {
	const issued = await t.host.root(
		async (ctx) =>
			(await ctx.get(SignIns, {})).issue(
				{
					person: who.person,
					name: who.name,
					provider: "test",
					subject: who.person,
					label: "test",
					kind: "browser",
				},
				ctx,
			),
		context,
	);
	return { ...who, signIn: issued.signIn, token: issued.token };
}

/** Runs `fn` as `who` on the server, their sign-in the call's (as a page's call carries it). */
function as<T>(who: Signed, fn: (ctx: Ctx<PiRoamPrincipal>) => Promise<T>): Promise<T> {
	const principal = { kind: "person", person: who.person, name: who.name, signIn: who.signIn } as PiRoamPrincipal;
	return t.host.root(fn, context, { principal });
}

const http = (path: string) => `http://127.0.0.1:${t.port}${path}`;

/** The speech service's address and a token dropped as Anna, its admin. */
async function setUp(url: string, token: string): Promise<void> {
	const drop = await as(anna, async (ctx) => {
		const ref = await ctx.get(SpeechKind.contract, { workspace: pi, thing: speech as never });
		await ref.setUrl!({ url }, ctx);
		return ref.tokenDrop!({}, ctx);
	});
	const stored = await fetch(http(drop.path), { method: "POST", body: token });
	assert.equal(stored.status, 200, await stored.clone().text());
	assert.equal((await fetch(http(drop.path), { method: "POST", body: token })).status, 404, "a drop is used once");
}

/** A voice room's socket for `who`: its messages as they come, and a way to wait for one. */
async function room(who: Signed, at: "conversation" | "start" = "conversation", more = "") {
	const { url } = await as(who, async (ctx) => {
		const service = await ctx.get(VoiceService, {});
		return at === "start" ? service.startUrl({}, ctx) : service.roomUrl({ session, conversation: CONVERSATION }, ctx);
	});
	const socket = new WebSocket(`ws://127.0.0.1:${t.port}${url}${more}`);
	socket.binaryType = "arraybuffer";
	const texts: { type: string; [key: string]: unknown }[] = [];
	const frames: Uint8Array[] = [];
	const waiters = new Set<() => void>();
	socket.addEventListener("message", (event) => {
		if (typeof event.data === "string") texts.push(JSON.parse(event.data));
		else frames.push(new Uint8Array(event.data as ArrayBuffer));
		for (const wake of [...waiters]) wake();
	});
	await new Promise<void>((resolve, reject) => {
		socket.addEventListener("open", () => resolve(), { once: true });
		socket.addEventListener("error", () => reject(new Error("the room's socket failed")), { once: true });
	});
	/** Resolves once `check` holds over what came (within `ms`). */
	const wait = (check: () => boolean, what: string, ms = 10_000) =>
		new Promise<void>((resolve, reject) => {
			if (check()) return resolve();
			const timer = setTimeout(() => {
				waiters.delete(wake);
				reject(new Error(`timed out waiting for ${what}: ${JSON.stringify(texts.map((m) => m.type))}`));
			}, ms);
			const wake = () => {
				if (!check()) return;
				clearTimeout(timer);
				waiters.delete(wake);
				resolve();
			};
			waiters.add(wake);
		});
	return { socket, texts, frames, wait };
}

before(async () => {
	fake = await fakeSpeech(TOKEN);
	copy = await pluginCopy();
	await withFakeServer(copy);
	t = await testServer({ plugins: [copy] }, context);
	const owner = await machineOwner(t, context);
	anna = await signedIn(owner);
	pi = (await thingsStore(t.host, context)).pi;
	place = await t.host.root(async (ctx) => {
		const made = await makeWorkspace(
			await ctx.get(Things, {}),
			SessionWorkspace,
			{ workspace: pi, name: "Talking", input: {}, by: { kind: "person", person: anna.person } },
			ctx,
		);
		return made.workspace;
	}, context);
	session = sessionOf(place);
	leo = await signedIn(await person(t, { name: "Leo", in: [place], role: "viewer" }, context));
	speech = await t.host.root(async (ctx) => {
		// Pi's file vault is made when its kind registers: a secret put before it is refused.
		const vault = await ctx.get(OneThing, { kind: FileVaultKind.name });
		await until(vault.thing, (id) => id !== "", within("the file vault", ctx));
		const one = await ctx.get(OneThing, { kind: SpeechKind.name });
		return until(one.thing, (id) => id !== "", within("the seeded speech service", ctx));
	}, context);
});

after(async () => {
	await t?.close(context);
	await fake?.close();
	if (copy !== undefined) await rm(copy, { recursive: true, force: true });
});

describe("a person's choices", () => {
	it("are saved, each of them", async () => {
		const voice = { engine: "supertonic", voice: "supertonic-M1", speed: 1.2, language: "vi" };
		for (const [preference, value] of [
			[VoicePreference, voice],
			[SpeakingPreference, { speed: 1.1, language: "vi" }],
			[PausePreference, 1],
			[LongestPreference, 1.5],
			[HeardPreference, "vi"],
			[HeardPreference, "zh-Hans"],
			[HeardPreference, null],
		] as const)
			await as(leo, async (ctx) => {
				const mine = await ctx.get(MyPreferences, { key: preference.name });
				await mine.set({ version: preference.version, value }, ctx);
				const saved = await until(
					mine.current,
					(now) => JSON.stringify(now.value) === JSON.stringify(value),
					within(preference.name, ctx),
				);
				assert.equal(saved.version, preference.version);
			});
	});
});

describe("a fresh install", () => {
	it("is for this machine, and runs and downloads nothing until somebody sets it up", async () => {
		await as(anna, async (ctx) => {
			const ref = await ctx.get(SpeechKind.contract, { workspace: pi, thing: speech as never });
			await until(ref.own!, (own) => own, within("this machine", ctx));
			assert.deepEqual([ref.asked!.value, ref.ownProgress!.value.phase, ref.url!.value], [false, "off", ""]);
			const service = await ctx.get(VoiceService, {});
			assert.deepEqual([service.configured.value, service.failure.value], [false, null], "it can't be used yet");
			await until(service.setup, ({ state }) => state === "unasked", within("nobody set it up", ctx));
			await until(service.manage, (may) => may, within("its admin may", ctx));
		});
	});
});

describe("the speech service", () => {
	it("is seeded in Global, set by its admin, its token dropped once and kept in Secrets only", async () => {
		await setUp(fake.url, TOKEN);
		await as(anna, async (ctx) => {
			const ref = await ctx.get(SpeechKind.contract, { workspace: pi, thing: speech as never });
			await until(ref.tokenSet!, (set) => set, within("the token set", ctx));
			await until(ref.url!, (url) => url === fake.url, within("the address", ctx));
			// An address set before there was a choice stays in use.
			await until(ref.own!, (own) => !own, within("the other machine", ctx));
		});
		const row = await t.host.root(
			async (ctx) => (await (await ctx.get(VoiceStore, {})).speeches.one.page({ speech }, 1, ctx)).items[0],
			context,
		);
		assert.ok(row !== undefined && row.token !== "" && !row.token.includes(TOKEN), "the store keeps a handle only");
		// Leo, a Viewer of the session, reads it where it comes down to him, and changes nothing.
		await as(leo, async (ctx) => {
			const ref = await ctx.get(SpeechKind.contract, { workspace: place, thing: speech as never });
			assert.equal(ref.setToken, undefined);
			assert.equal(ref.tokenDrop, undefined);
			await until(ref.url!, (url) => url === fake.url, within("Leo reads the address", ctx));
		});
	});

	it("lists its voices for people, with its version", async () => {
		await as(leo, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			await until(service.configured, (on) => on, within("configured", ctx));
			const voices = await until(service.voices, (value) => value !== null, within("the voices", ctx));
			assert.deepEqual([voices?.voices.length, voices?.languages.length, service.version.value], [2, 2, "0.2.0"]);
		});
	});

	it("is used only when it is pi-speech, new enough, with the token and its models", async () => {
		const failure = (kind: string, detail: string, configured: boolean) =>
			as(anna, async (ctx) => {
				const service = await ctx.get(VoiceService, {});
				await service.refresh(ctx);
				assert.deepEqual(service.failure.value, { kind, detail });
				assert.deepEqual([service.configured.value, service.voices.value], [configured, null], kind);
			});
		/** What a voice room of Anna's is closed with. */
		const closed = async () => {
			const { url } = await as(anna, async (ctx) =>
				(await ctx.get(VoiceService, {})).roomUrl({ session, conversation: CONVERSATION }, ctx),
			);
			const socket = new WebSocket(`ws://127.0.0.1:${t.port}${url}`);
			return new Promise<number>((resolve) => socket.addEventListener("close", (event) => resolve(event.code)));
		};
		const rooms = fake.rooms.length;
		// The service this plugin once had: it answers, and is no pi-speech.
		fake.health = { ok: true };
		await failure("other", "", false);
		assert.equal(await closed(), 1013);
		const sample = await fetch(http(`${SAMPLE_PATH}?voice=supertonic-F1&speed=1&language=en`), {
			headers: { Authorization: `Bearer ${anna.token}` },
		});
		assert.equal(sample.status, 503);
		fake.health = { ...OURS, version: "0.1.9", api: 0 };
		await failure("old", "0.1.9", false);
		assert.equal(await closed(), 1013);
		assert.equal(fake.rooms.length, rooms, "nothing was sent there");
		fake.health = { ...OURS, version: "3.0.0", api: 7 };
		fake.models = { state: "downloading", done: 3, total: 4, error: null };
		await failure("models", "75", false);
		fake.models = READY;
		// Looked at again by itself while somebody looks.
		await as(anna, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			await until(service.voices, (voices) => voices !== null, within("its models are there", ctx));
			assert.equal(service.version.value, "3.0.0", "a newer one is as good");
		});
		fake.health = OURS;
		const set = (change: { url: string } | { token: string }) =>
			as(anna, async (ctx) => {
				const ref = await ctx.get(SpeechKind.contract, { workspace: pi, thing: speech as never });
				await ("url" in change ? ref.setUrl!(change, ctx) : ref.setToken!(change, ctx));
			});
		await set({ token: "another" });
		await failure("token", "", false);
		await set({ token: TOKEN });
		// Nobody listens there any more.
		const gone = await fakeSpeech(TOKEN);
		await gone.close();
		await set({ url: gone.url });
		await failure("unreachable", "ECONNREFUSED", true);
		await set({ url: fake.url });
	});
});

describe("Qwen", () => {
	const post = (who: Signed, path: string, body: string | Uint8Array<ArrayBuffer>) =>
		fetch(http(path), { method: "POST", headers: { Authorization: `Bearer ${who.token}` }, body });
	const recording = { name: "Me", text: "What I say.", audio: Buffer.from("sound").toString("base64") };

	it("are added by the admin alone, followed until they are there", async () => {
		await as(leo, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			await until(service.parts, ({ qwen }) => qwen.state === "missing", within("not there yet", ctx));
			await assert.rejects(service.download({ parts: ["qwen"] }, ctx), /needs Manage on the speech service/);
			await assert.rejects(service.remove({ parts: ["qwen"] }, ctx), /needs Manage on the speech service/);
		});
		assert.equal(fake.qwen, "missing");
		await as(anna, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			await service.download({ parts: ["qwen"] }, ctx);
			await until(service.parts, ({ qwen }) => qwen.state === "downloading", within("it downloads", ctx));
			assert.equal(service.setup.value.state, "ready", "voice mode goes on meanwhile");
			assert.equal(service.voices.value?.qwen, null, "nobody can use them yet");
			fake.qwen = "slow";
			// Nobody asks: it looks again by itself.
			await until(service.parts, ({ qwen }) => qwen.state === "slow", within("too slow", ctx));
			assert.deepEqual([service.parts.value.qwen.factor, service.voices.value?.qwen], [1.4, null]);
			await service.acceptQwen(ctx);
			await until(service.voices, (voices) => voices?.qwen != null, within("they are there", ctx));
			assert.equal(service.parts.value.qwen.state, "ready");
		});
	});

	it("are made of a recording by the admin alone, for everyone, and speak from then on", async () => {
		const heard = await post(anna, TRANSCRIPT_PATH, new Uint8Array(100));
		assert.deepEqual(await heard.json(), { text: "heard 100 bytes" });
		assert.equal((await fetch(http(VOICE_PATH), { method: "POST", body: "{}" })).status, 401);
		for (const path of [VOICE_PATH, TRANSCRIPT_PATH])
			assert.equal((await post(leo, path, JSON.stringify(recording))).status, 403, "who doesn't manage it");
		assert.equal((await post(anna, VOICE_PATH, JSON.stringify({ name: "Me" }))).status, 400);
		const silent = await post(anna, VOICE_PATH, JSON.stringify({ ...recording, audio: "" }));
		assert.deepEqual([silent.status, await silent.json()], [400, { error: "the recording is silent" }]);
		const made = await post(anna, VOICE_PATH, JSON.stringify(recording));
		assert.equal(made.status, 200);
		const { voice } = (await made.json()) as { voice: string };
		assert.deepEqual(fake.made.get(voice), recording);
		await as(leo, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			const seen = await until(service.voices, (now) => now?.qwen?.voices.length === 1, within("it", ctx));
			assert.deepEqual(seen?.qwen?.voices, [{ id: voice, name: "Me", made: true, language: "" }]);
			const speaker = await until(service.speaker, (now) => now?.qwen === voice, within("it speaks", ctx));
			assert.equal(speaker?.model, "qwen");
			const global = await ctx.get(SpeechKind.contract, { workspace: place, thing: speech as never });
			assert.equal(global.choose, undefined, "who doesn't manage it");
			await assert.rejects(service.removeVoice({ voice: voice as never }, ctx), /needs Manage/);
		});
		await as(anna, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			const global = await ctx.get(SpeechKind.contract, { workspace: pi, thing: speech as never });
			await global.choose!({ model: "supertonic", voice: "supertonic-M1" as never }, ctx);
			await until(service.speaker, (now) => now?.model === "supertonic", within("Supertonic again", ctx));
			// Each model keeps its voice.
			await global.choose!({ model: "qwen" }, ctx);
			const back = await until(service.speaker, (now) => now?.model === "qwen", within("Qwen again", ctx));
			assert.deepEqual(back, { model: "qwen", supertonic: "supertonic-M1", qwen: voice });
			await service.removeVoice({ voice: voice as never }, ctx);
			assert.equal(fake.made.size, 0);
			await until(service.voices, (now) => now?.qwen?.voices.length === 0, within("gone", ctx));
		});
	});

	it("speak at a place as its own Speech service says, and in rooms another plugin opens there", async () => {
		/** Runs `fn` with the door, as another plugin's server code finds it. */
		const door = async <T>(fn: (door: SpeechDoor, ctx: Ctx) => Promise<T>) => {
			const found = (await t.host.registry(SpeechDoors, context)).value;
			assert.ok(found);
			return t.host.root((ctx) => fn(found, ctx), context);
		};
		const by = { kind: "plugin", plugin: "badlogic.voice" } as never;
		for (const id of ["qwen-en", "qwen-de"]) fake.made.set(id, { name: id, text: "", audio: "" });
		await as(anna, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			await service.refresh(ctx);
			await until(service.voices, (now) => now?.qwen?.voices.length === 2, within("two voices", ctx));
			const global = await ctx.get(SpeechKind.contract, { workspace: pi, thing: speech as never });
			await global.choose!({ model: "supertonic", voice: "supertonic-M1" as never }, ctx);
			assert.equal(await until(global.global!, (is) => is, within("Global's", ctx)), true);
		});
		await door(async (talk, ctx) => {
			assert.equal(await talk.at(place, ctx), speech, "Global's, from above");
			assert.deepEqual(await talk.look(speech as never, ctx), { state: "ready", model: "supertonic" });
			const own = await talk.give({ workspace: place, language: "de", by }, ctx);
			assert.notEqual(own, speech);
			assert.equal(await talk.give({ workspace: place, language: "en", by }, ctx), own, "there is one");
			assert.equal(await talk.at(place, ctx), own);
			assert.deepEqual(await talk.look(own, ctx), { state: "ready", model: "qwen" });
			const socket = (await talk.room(own, "p2-test-door", { id: "kid", name: "Leo", language: "de" }, ctx))!;
			const voices = () =>
				fake.rooms
					.find((one) => one.headers.room === "p2-test-door")
					?.commands.map(({ type, voice, language }) => `${type} ${voice} ${language}`) ?? [];
			const hears = async (count: number) => {
				for (let tries = 0; tries < 200 && voices().length < count; tries++)
					await new Promise((resolve) => setTimeout(resolve, 25));
			};
			await hears(2);
			assert.deepEqual(voices(), ["vad undefined undefined", "config qwen-de de"]);
			await as(anna, async (as) => {
				const ref = await as.get(SpeechKind.contract, { workspace: place, thing: own });
				const at = await as.get(SpeakerAt, { workspace: place });
				const speaker = await at.speaker.watch(as);
				speaker.start(async () => {});
				const speaks = async (is: (now: typeof speaker.value) => boolean) => {
					for (let tries = 0; tries < 200 && !is(speaker.value); tries++)
						await new Promise((resolve) => setTimeout(resolve, 25));
					assert.ok(is(speaker.value), JSON.stringify(speaker.value));
				};
				await speaks((now) => now?.qwen === "qwen-de");
				assert.equal(await until(ref.global!, (is) => !is, within("not Global's", as)), false);
				await assert.rejects(ref.setOwn!({ own: false }, as), /in Global/);
				await assert.rejects(ref.setUrl!({ url: "http://127.0.0.1:1" }, as), /in Global/);
				await ref.choose!({ model: "qwen", voice: "qwen-en" as never }, as);
				await hears(3);
				await ref.choose!({ model: null }, as);
				await speaks((now) => now?.supertonic === "supertonic-M1");
				await hears(4);
				await speaker.stop();
			});
			assert.deepEqual(voices().slice(2), ["config qwen-en de", "config supertonic-M1 de"]);
			// What ends an utterance is Global's: every room hears it at once.
			await as(anna, async (as) => {
				const ref = await as.get(SpeechKind.contract, { workspace: pi, thing: speech as never });
				await ref.setEnds!({ ends: "smart" }, as);
				await until(ref.ends!, (now) => now === "smart", within("smart", as));
				const there = await as.get(SpeechKind.contract, { workspace: place, thing: own });
				await assert.rejects(there.setEnds!({ ends: "pause" }, as), /in Global/);
				await hears(5);
				await ref.setEnds!({ ends: "pause" }, as);
				await hears(6);
			});
			const vads = fake.rooms
				.find((one) => one.headers.room === "p2-test-door")
				?.commands.filter(({ type }) => type === "vad");
			assert.deepEqual(vads, [
				{ type: "vad", silence: 0.8, turn: false },
				{ type: "vad", silence: 2, turn: true, fixed: 0.8 },
				{ type: "vad", silence: 0.8, turn: false },
			]);
			socket.close();
			await (await ctx.get(Things, {})).remove({ thing: own }, ctx);
			assert.equal(await talk.at(place, ctx), speech, "Global's again");
		});
		fake.made.clear();
		await as(anna, async (ctx) => (await ctx.get(VoiceService, {})).refresh(ctx));
	});

	it("are removed by the admin; what was made stays for the next time", async () => {
		await post(anna, VOICE_PATH, JSON.stringify(recording));
		await as(anna, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			// Supertonic goes, Qwen stays; the other way round again.
			await service.remove({ parts: ["supertonic"] }, ctx);
			await until(service.parts, ({ supertonic }) => supertonic.state === "missing", within("one gone", ctx));
			assert.deepEqual([service.configured.value, fake.qwen], [true, "ready"]);
			await assert.rejects(service.remove({ parts: ["qwen"] }, ctx), /one speech engine stays/);
			assert.equal(fake.qwen, "ready");
			fake.supertonic = "ready";
			await service.refresh(ctx);
			await service.remove({ parts: ["qwen"] }, ctx);
			await until(service.parts, ({ qwen }) => qwen.state === "missing", within("gone", ctx));
			assert.equal(service.voices.value?.qwen, null);
		});
		assert.equal(fake.made.size, 1);
		fake.made.clear();
	});
});

describe("a person's voice room", () => {
	it("bridges to the service's room as the person, the page's commands filtered, audio both ways", async () => {
		const r = await room(anna);
		await r.wait(() => r.texts.some((m) => m.type === "welcome"), "welcome");
		r.socket.send(JSON.stringify({ type: "config", voice: "supertonic-M1", speed: 1.1 }));
		r.socket.send(JSON.stringify({ type: "bogus" }));
		r.socket.send(JSON.stringify({ type: "speak", id: "a-0", text: "Hello." }));
		await r.wait(() => r.texts.some((m) => m.type === "tts_done"), "the sentence said");
		assert.equal(r.frames.length, 1, "the speech's audio");
		assert.equal(r.frames[0]?.[0], 1, "kind 1: the agent's speech");
		r.socket.send(new Uint8Array(640));
		await r.wait(() => r.texts.some((m) => m.type === "final"), "the transcript");
		const connection = fake.rooms.at(-1)!;
		assert.match(connection.headers.room ?? "", /^p2-roam-[0-9a-f]{40}$/);
		assert.equal(connection.headers.id, anna.person.replace(/[^A-Za-z0-9_-]/g, ""));
		assert.equal(connection.headers.role, "owner");
		assert.equal(decodeURIComponent(connection.headers.name ?? ""), anna.name);
		assert.deepEqual(
			connection.commands.map((command) => command.type),
			["config", "speak"],
			"only the room's commands pass",
		);
		assert.equal(connection.audioBytes, 640);
		r.socket.close();
	});

	it("is one of its own at each start of a session, and says when nothing will be said in it", async () => {
		const rooms: (string | undefined)[] = [];
		for (const more of ["", "&quiet=1"]) {
			const r = await room(anna, "start", more);
			await r.wait(() => r.texts.some((m) => m.type === "welcome"), "welcome");
			r.socket.send(new Uint8Array(640));
			await r.wait(() => r.texts.some((m) => m.type === "final"), "the transcript");
			const connection = fake.rooms.at(-1)!;
			assert.equal(connection.quiet, more !== "");
			assert.equal(connection.headers.role, "owner");
			rooms.push(connection.headers.room);
			r.socket.close();
		}
		assert.notEqual(rooms[0], rooms[1]);
	});

	it("is refused for a reader who may not send to the session's agent", async () => {
		await refused(
			as(leo, async (ctx) =>
				(await ctx.get(VoiceService, {})).roomUrl({ session, conversation: CONVERSATION }, ctx),
			),
			"forbidden",
		);
	});
});

describe("the routes", () => {
	it("plays a voice's sample and takes the voice log for a signed-in person, nobody else", async () => {
		const query = new URLSearchParams({ voice: "supertonic-F1", speed: "1.1", language: "de" });
		const auth = { Authorization: `Bearer ${anna.token}` };
		const sample = await fetch(http(`${SAMPLE_PATH}?${query}`), { headers: auth });
		assert.equal(sample.status, 200);
		assert.equal(sample.headers.get("content-type"), "audio/wav");
		assert.deepEqual(Buffer.from(await sample.arrayBuffer()), FAKE_WAV);
		assert.deepEqual(fake.spoken.at(-1), {
			text: SAMPLE_TEXT.de,
			voice: "supertonic-F1",
			speed: 1.1,
			language: "de",
		});
		assert.equal((await fetch(http(`${SAMPLE_PATH}?${query}`))).status, 401);
		const logged = await fetch(http(LOG_PATH), {
			method: "POST",
			headers: { ...auth, "Content-Type": "application/json" },
			body: JSON.stringify({ client: "abc", events: [{ t: Date.now(), message: "hello from the test" }] }),
		});
		assert.equal(logged.status, 200);
	});
});

describe("the speech service run on this machine", () => {
	/** The speech service as Anna, its admin, holds it. */
	const asAdmin = <T>(fn: (ref: Awaited<ReturnType<typeof held>>, ctx: Ctx<PiRoamPrincipal>) => Promise<T>) =>
		as(anna, async (ctx) => fn(await held(ctx), ctx));
	const held = (ctx: Ctx<PiRoamPrincipal>) => ctx.get(SpeechKind.contract, { workspace: pi, thing: speech as never });

	it("is started once its admin accepts the licence, serves voice mode without an address or a token, and stops for the address", async () => {
		await asAdmin(async (ref, ctx) => {
			const progress = await until(ref.ownProgress!, (now) => now.supported, within("its state", ctx));
			assert.equal(progress.phase, "off", "nothing runs until somebody asks for it");
			await ref.setOwn!({ own: true }, ctx);
			await until(ref.own!, (own) => own, within("this machine", ctx));
			assert.equal(ref.asked!.value, false, "its licence isn't accepted yet");
			await (await ctx.get(VoiceService, {})).download({ parts: ["supertonic"] }, ctx);
			await until(ref.ownProgress!, (now) => now.phase === "ready", within("it runs", ctx));
			assert.equal(await until(ref.own!, (own) => own, within("own", ctx)), true);
			assert.equal(ref.asked!.value, true);
		});
		await as(leo, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			await until(service.voices, (voices) => voices?.voices.length === 1, within("its voices", ctx));
			assert.equal(service.configured.value, true);
			const ref = await ctx.get(SpeechKind.contract, { workspace: place, thing: speech as never });
			assert.equal(ref.setOwn, undefined, "a Viewer changes nothing");
			assert.deepEqual([service.setup.value.state, service.manage.value, service.stored.value], ["ready", false, 0]);
			await assert.rejects(service.download({ parts: ["supertonic"] }, ctx), /needs Manage on the speech service/);
			await assert.rejects(service.remove({ parts: ["supertonic"] }, ctx), /needs Manage on the speech service/);
		});
		await asAdmin(async (ref, ctx) => {
			await ref.setOwn!({ own: false }, ctx);
			await until(ref.ownProgress!, (now) => now.phase === "off", within("it stopped", ctx));
			// Back here: accepted once, it isn't asked again.
			await ref.setOwn!({ own: true }, ctx);
			await until(ref.ownProgress!, (now) => now.phase === "ready", within("it runs again", ctx));
			await ref.setOwn!({ own: false }, ctx);
			await until(ref.ownProgress!, (now) => now.phase === "off", within("it stopped again", ctx));
		});
		const kept = await t.host.root(
			async (ctx) => (await (await ctx.get(VoiceStore, {})).setups.all.page({}, 1, ctx)).items[0],
			context,
		);
		assert.deepEqual([kept?.licence, kept?.by, kept?.here], [LICENCE, anna.person, false]);
		await as(leo, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			await until(service.voices, (voices) => voices?.voices.length === 2, within("the address's voices", ctx));
		});
	});

	it("removes its models and the acceptance: as before the setup, also where it ran before one was asked for", async () => {
		const setUpHere = (ctx: Ctx<PiRoamPrincipal>) =>
			ctx.get(VoiceService, {}).then(async (service) => {
				const ref = await held(ctx);
				await ref.setOwn!({ own: true }, ctx);
				await until(ref.own!, (own) => own, within("this machine", ctx));
				await service.download({ parts: ["supertonic"] }, ctx);
				await until(service.setup, ({ state }) => state === "ready", within("ready", ctx));
				await until(service.stored, (bytes) => bytes > 0, within("its models counted", ctx));
				return service;
			});
		const removed = (service: Awaited<ReturnType<typeof setUpHere>>, ctx: Ctx<PiRoamPrincipal>) =>
			Promise.all([
				until(service.setup, ({ state }) => state === "unasked", within("as before the setup", ctx)),
				until(service.stored, (bytes) => bytes === 0, within("nothing left", ctx)),
				until(service.configured, (usable) => !usable, within("not usable", ctx)),
			]);
		await asAdmin(async (ref, ctx) => {
			const service = await setUpHere(ctx);
			await service.remove({ parts: ["supertonic", "qwen"] }, ctx);
			await removed(service, ctx);
			assert.deepEqual([ref.own!.value, ref.asked!.value, ref.ownProgress!.value.phase], [true, false, "off"]);
			await setUpHere(ctx);
		});
		// As a Pi that ran it here before the licence was asked for left it: running, no row of an acceptance.
		const store = new DatabaseSync(join(t.dataDir, "server", "store.sqlite"), { timeout: 5000 });
		const gone = store.prepare('DELETE FROM "badlogic.voice.store:badlogic.voice.setups"').run();
		store.close();
		assert.equal(gone.changes, 1);
		await asAdmin(async (ref, ctx) => {
			const service = await ctx.get(VoiceService, {});
			assert.deepEqual([service.setup.value.state, ref.asked!.value], ["ready", true], "it goes on");
			await service.remove({ parts: ["supertonic", "qwen"] }, ctx);
			await removed(service, ctx);
			assert.equal(ref.own!.value, true);
			await assert.rejects(service.download({ parts: ["parakeet"] }, ctx), /at least one speech engine/);
			// Qwen alone: Supertonic isn't fetched, and its licence isn't accepted.
			await service.download({ parts: ["qwen"] }, ctx);
			await until(service.setup, ({ state }) => state === "ready", within("ready with Qwen", ctx));
			const alone = await until(service.parts, ({ qwen }) => qwen.state === "ready", within("Qwen", ctx));
			assert.equal(alone.supertonic.state, "missing");
			const licence = async () =>
				(await (await ctx.get(VoiceStore, {})).setups.all.page({}, 1, ctx)).items[0]?.licence;
			assert.equal(await licence(), "");
			// One more, while it runs; then only that one.
			await service.download({ parts: ["supertonic"] }, ctx);
			await until(service.parts, ({ supertonic }) => supertonic.state === "ready", within("Supertonic", ctx));
			assert.equal(await licence(), LICENCE);
			await service.remove({ parts: ["qwen"] }, ctx);
			await until(service.parts, ({ qwen }) => qwen.state === "missing", within("Qwen gone", ctx));
			assert.equal(service.setup.value.state, "ready");
			await service.remove({ parts: ["supertonic", "qwen"] }, ctx);
			await removed(service, ctx);
			// Asked for alone, it brings no Qwen.
			await setUpHere(ctx);
			assert.equal(
				(await until(service.parts, ({ qwen }) => qwen.state !== "none", within("known", ctx))).qwen.state,
				"missing",
			);
			await ref.setOwn!({ own: false }, ctx);
			await until(ref.ownProgress!, (now) => now.phase === "off", within("it stopped", ctx));
		});
	});
});

/** The real service's token file, when the real round trip is asked for. */
const REAL = process.env.BADLOGIC_VOICE_REAL;

const REAL_URL = process.env.BADLOGIC_VOICE_REAL_URL;
const NO_REAL = REAL === undefined || REAL_URL === undefined;

describe("a real pi-speech", { skip: NO_REAL ? "BADLOGIC_VOICE_REAL and _URL are not set" : false }, () => {
	it("speaks a sentence in the room and hears it back as the microphone, through the bridge", async () => {
		const env = readFileSync(REAL!, "utf8");
		const token = /^VOICE_TOKEN=(.*)$/m.exec(env)?.[1]?.trim() ?? "";
		assert.ok(token !== "", "VOICE_TOKEN in the file");
		await setUp(REAL_URL!, token);
		const voices = await as(anna, async (ctx) => {
			const service = await ctx.get(VoiceService, {});
			return until(service.voices, (value) => value !== null, within("the real voices", ctx));
		});
		console.log(`real voices: ${voices?.voices.length}`);
		// A sample through the route: a WAV of the sentence.
		const query = new URLSearchParams({ voice: "supertonic-F1", speed: "1", language: "en" });
		const sample = await fetch(http(`${SAMPLE_PATH}?${query}`), {
			headers: { Authorization: `Bearer ${anna.token}` },
		});
		assert.equal(sample.status, 200);
		const wav = new Uint8Array(await sample.arrayBuffer());
		console.log(`real sample: ${wav.byteLength} bytes of audio/wav`);
		// The room: a sentence spoken comes back as audio.
		const r = await room(anna);
		await r.wait(() => r.texts.some((m) => m.type === "welcome"), "welcome", 20_000);
		r.socket.send(JSON.stringify({ type: "config", voice: "supertonic-F1", speed: 1 }));
		r.socket.send(JSON.stringify({ type: "speak", id: "real-0", text: "Hello from Pi Roam's voice mode." }));
		await r.wait(() => r.texts.some((m) => m.type === "tts_done" && m.id === "real-0"), "the sentence said", 60_000);
		const audio = r.frames.filter((frame) => frame[0] === 1).reduce((sum, frame) => sum + frame.byteLength, 0);
		const start = r.texts.find((m) => m.type === "tts_start");
		console.log(`real speech: ${audio} bytes of PCM at ${String(start?.sampleRate)} Hz`);
		assert.ok(audio > 10_000, "the sentence's audio came back");
		// The sample's sentence as the microphone (16 kHz PCM16, 20 ms frames, then a second of silence): its words come
		// back as the transcript.
		// In real time, as a microphone sends it: the room drops audio that comes faster.
		const pcm = pcm16k(wav);
		const frame = 320;
		const audioFrames = [];
		for (let at = 0; at < pcm.length; at += frame) audioFrames.push(pcm.slice(at, at + frame));
		for (let index = 0; index < 75; index++) audioFrames.push(new Int16Array(frame));
		const started = performance.now();
		for (const [index, each] of audioFrames.entries()) {
			const due = started + index * 20 - performance.now();
			if (due > 0) await new Promise((resolve) => setTimeout(resolve, due));
			r.socket.send(each);
		}
		// The service ends an utterance at each pause: "Hi." comes first, the rest after it.
		const heard = () =>
			r.texts
				.filter((m) => m.type === "final")
				.map((m) => String(m.text))
				.join(" ");
		await r
			.wait(() => /sound|answers|read/i.test(heard()), "the transcript", 60_000)
			.catch((error: unknown) => {
				console.log(
					`real room said: ${JSON.stringify(r.texts.filter((m) => m.type === "final" || m.type === "error"))}`,
				);
				throw error;
			});
		console.log(`real transcript: ${JSON.stringify(heard())}`);
		r.socket.close();
	});
});

/** A 16-bit mono WAV's samples at 16 kHz (linear resampling). */
function pcm16k(wav: Uint8Array): Int16Array {
	const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
	let rate = 16000;
	let at = 12;
	while (at + 8 <= wav.byteLength) {
		const id = String.fromCharCode(...wav.slice(at, at + 4));
		const size = view.getUint32(at + 4, true);
		if (id === "fmt ") rate = view.getUint32(at + 12, true);
		if (id === "data") {
			const count = Math.floor(Math.min(size, wav.byteLength - at - 8) / 2);
			const samples = new Int16Array(count);
			for (let index = 0; index < count; index++) samples[index] = view.getInt16(at + 8 + index * 2, true);
			const out = new Int16Array(Math.floor((count * 16000) / rate));
			for (let index = 0; index < out.length; index++) {
				const position = (index * rate) / 16000;
				const left = Math.floor(position);
				const right = Math.min(left + 1, count - 1);
				const fraction = position - left;
				out[index] = Math.round((samples[left] ?? 0) * (1 - fraction) + (samples[right] ?? 0) * fraction);
			}
			return out;
		}
		at += 8 + size + (size % 2);
	}
	throw new Error("no data chunk in the WAV");
}
