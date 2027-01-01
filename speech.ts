// The speech service on the server: the Speech service kind (its address in the store, its token in Secrets), what
// people see of it (`VoiceService`: its voices, or why it can't be used, asked again when its address or token changes, and a
// voice room's single-use address), the token drop, and the helpers the bridge and the routes use (the service as
// it is now, its token lent to one call and cleared after).

import { randomBytes } from "node:crypto";
import {
	allow,
	bool,
	type Ctx,
	constant,
	deny,
	type FacetHost,
	forbidden,
	method,
	nul,
	PI_WORKSPACE,
	type PiRoamPrincipal,
	type Reference,
	type Self,
	type SessionId,
	str,
	type ThingId,
	ThingsList,
	union,
	until,
	type Watchable,
	withAbortSignal,
} from "@earendil-works/pi-roam/v1";
import {
	callerKey,
	callerOfPrincipal,
	givesTo,
	SessionAccess,
	Things,
	thingServer,
} from "@earendil-works/pi-roam/v1/server";
import { Secrets, withSecret } from "@earendil-works/pi-roam/v1/server/secrets";
import { SignIns } from "@earendil-works/pi-roam/v1/server/sign-in";
import {
	ENGINE,
	type Ends,
	type OwnProgress,
	PartStates,
	QWEN,
	ROOM_PATH,
	ServiceFailure,
	Setup,
	type Speaker,
	SpeakerAt,
	type SpeechId,
	SpeechKind,
	START_PATH,
	TOKEN_PATH,
	VoiceService,
	Voices,
} from "./contract.ts";
import { OwnSpeech, ownAddress } from "./own-speech.ts";
import { chosen, isBusy, isUsable, NO_PARTS, partsOf, presentIn, together } from "./parts.ts";
import { voicePlugin } from "./plugin.ts";
import { askServer, isOurs, reasonOf } from "./server-check.ts";
import { MOST, VoiceStore } from "./store.ts";

/** How long a token drop's address takes a token. */
const DROP_MS = 5 * 60_000;

/** How long the service may take to answer. */
const ANSWER_MS = 10_000;

/** How long making a voice may take: the first one waits for the model to load. */
const MAKING_MS = 120_000;

/** How soon a service still downloading its models is asked again. */
const MODELS_MS = 5_000;
const BUSY_MS = 2_000;

/** An address as stored: no trailing slash. */
export const normalizeUrl = (url: string): string => url.trim().replace(/\/+$/, "");

/**
 * What the server knows of the speech service now (in memory, host lifetime): whether voice mode is offered, its voices
 * (null while it can't be used), why not, its version, and `refresh` asking it again.
 */
export const ServiceState = voicePlugin.local("service-state", {
	version: 3,
	params: {},
	members: {
		configured: bool(),
		voices: union([Voices, nul()]),
		/** How far each part is on its machine. */
		parts: PartStates,
		failure: union([ServiceFailure, nul()]),
		version: union([str(), nul()]),
		setup: Setup,
		refresh: method(),
	},
});

/** The token drops not used yet: the address's nonce, its service and when it ends (in memory, never written). */
const drops = new Map<string, { readonly speech: string; readonly expiresAt: number }>();

/** The speech service a token drop's `nonce` is for, used up now; none for an unknown or expired one. */
export function takeDrop(nonce: string): string | undefined {
	const now = Date.now();
	for (const [key, drop] of drops) if (drop.expiresAt < now) drops.delete(key);
	const found = drops.get(nonce);
	drops.delete(nonce);
	return found?.speech;
}

/** The speech service in use: its address, and its token's handle in Secrets, or the token of the one run here. */
export type SpeechAddress = { readonly speech: string; readonly url: string } & (
	| { readonly token: string }
	| { readonly ownToken: string }
);

/** The speech service in use (the first: there is one), none while it has no address or token, or isn't ready here. */
export async function currentSpeech(ctx: Ctx): Promise<SpeechAddress | undefined> {
	const store = await ctx.get(VoiceStore, {});
	const own = (await store.own.all.page({}, 10, ctx)).items.find((row) => row.on);
	if (own !== undefined) {
		const address = ownAddress();
		return address && { speech: own.speech, url: address.url, ownToken: address.token };
	}
	// This machine was chosen, but nobody accepted yet: an address of before isn't used instead.
	if ((await store.setups.all.page({}, 10, ctx)).items.some((row) => row.here)) return undefined;
	const rows = (await store.speeches.all.page({}, 10, ctx)).items;
	return rows.find((row) => row.url !== "" && row.token !== "");
}

/**
 * Where the speech service runs, from its rows: as chosen; else on this machine where the plugin has a server for it,
 * unless an address was set before there was a choice. `asked`: it is to run here, the voices' licence accepted.
 */
export function whereOf(
	ran: readonly { readonly on: boolean }[],
	setups: readonly { readonly here: boolean }[],
	addresses: readonly { readonly url: string }[],
	supported: boolean,
): { readonly own: boolean; readonly asked: boolean } {
	const asked = ran[0]?.on ?? false;
	const chosen = setups[0]?.here ?? ran[0]?.on;
	return { own: chosen ?? (supported && (addresses[0]?.url ?? "") === ""), asked };
}

/** What stands between a person and voice mode (`Setup`). */
export function setupOf(
	where: { readonly own: boolean; readonly asked: boolean },
	progress: OwnProgress,
	configured: boolean,
): Setup {
	const at = (state: Setup["state"], change: Partial<Setup> = {}): Setup => ({
		state,
		percent: 0,
		total: 0,
		problem: null,
		...change,
	});
	// Not accepted, or no longer (its models are being removed): whatever still runs is on its way out.
	if (where.own && !where.asked) return at("unasked");
	if (configured) return at("ready");
	if (!where.own) return at("elsewhere");
	const { phase, done, total, problem } = progress;
	if (phase === "failed") return at("failed", { problem });
	if (phase !== "downloading") return at("starting");
	return at("downloading", { percent: total === 0 ? 0 : Math.floor((done / total) * 100), total });
}

/** `currentSpeech`, but none where what answers is no pi-speech, or too old a one. */
export async function usableSpeech(ctx: Ctx): Promise<SpeechAddress | undefined> {
	const speech = await currentSpeech(ctx);
	return speech === undefined || "ownToken" in speech || (await isOurs(speech.url)) ? speech : undefined;
}

/** Runs `use` with the speech service's token, cleared after. */
export async function withToken<T>(speech: SpeechAddress, ctx: Ctx, use: (token: string) => Promise<T>): Promise<T> {
	if ("ownToken" in speech) return use(speech.ownToken);
	const secrets = await ctx.get(Secrets, {});
	return withSecret(
		secrets,
		{ thing: speech.speech as ThingId, token: speech.token as never },
		(value) => use(new TextDecoder().decode(value)),
		ctx,
	);
}

/** Puts `token` in Secrets for speech service `speech` (replacing its last one), its handle in the store. */
export async function storeToken(speech: string, token: string, ctx: Ctx): Promise<void> {
	const store = await ctx.get(VoiceStore, {});
	const secrets = await ctx.get(Secrets, {});
	const value = new TextEncoder().encode(token);
	try {
		const found = (await store.speeches.one.page({ speech }, 1, ctx)).items[0];
		if (found !== undefined && found.token !== "")
			await secrets.replace({ thing: speech as ThingId, token: found.token as never, value }, ctx);
		else
			await store.setSpeech(
				{ speech, url: null, token: await secrets.put({ thing: speech as ThingId, value }, ctx) },
				ctx,
			);
	} finally {
		value.fill(0);
	}
}

type Asked = {
	voices: Voices | null;
	/** Null: nobody answered. */
	parts: PartStates | null;
	failure: ServiceFailure | null;
	version: string | null;
};
const NOTHING: Asked = { voices: null, parts: null, failure: null, version: null };

/** What the service has, or why it can't be used, asked now. */
async function askService(speech: SpeechAddress, ctx: Ctx): Promise<Asked> {
	const { failure, version } = await askServer(speech.url);
	if (failure !== null) return { ...NOTHING, failure, version };
	const fail = (kind: ServiceFailure["kind"], detail = "") => ({ ...NOTHING, failure: { kind, detail }, version });
	try {
		return await withToken(speech, ctx, async (token) => {
			const get = (path: string) =>
				fetch(`${speech.url}${path}`, {
					headers: { Authorization: `Bearer ${token}` },
					signal: AbortSignal.timeout(ANSWER_MS),
				});
			const listed = await get("/voices");
			if (listed.status === 401) return fail("token");
			const voices = listed.ok ? voicesOf(await listed.json()) : null;
			if (voices === null) return fail("unreachable", `HTTP ${listed.status}`);
			const parts = partsOf(await (await get("/models")).json());
			if (isUsable(parts)) return { voices, parts, failure: null, version };
			const { done, total } = together(parts, isBusy(parts) ? presentIn(parts) : []);
			return { ...fail("models", total === 0 ? "" : String(Math.floor((done / total) * 100))), parts };
		});
	} catch (error) {
		return fail("unreachable", reasonOf(error));
	}
}

/** `/voices`' answer as `Voices`, null when it has another shape. */
export function voicesOf(answer: unknown): Voices | null {
	type Named = { id?: unknown; name?: unknown; made?: unknown; language?: unknown }[];
	type Engine = { id?: unknown; state?: unknown; voices?: Named; languages?: Named; defaultLanguage?: unknown };
	const value = answer as {
		engines?: Engine[];
		heard?: Named;
		default?: { voice?: unknown; language?: unknown };
	} | null;
	const engines = Array.isArray(value?.engines) ? value.engines : [];
	const engine = engines.find(({ id }) => id === ENGINE);
	const there = engine?.state === undefined || engine.state === "ready";
	const qwen = engines.find(({ id, state }) => id === QWEN && state === "ready");
	const { voice, language } = value?.default ?? {};
	if (!Array.isArray(engine?.voices) || !Array.isArray(engine.languages)) return null;
	if (typeof voice !== "string" || typeof language !== "string") return null;
	const named = (list: Named) => list.map(({ id, name }) => ({ id: String(id), name: String(name) }));
	return {
		// Not there: nobody speaks with them. An older server says no state.
		voices: there ? named(engine.voices) : [],
		languages: named(engine.languages),
		...(Array.isArray(value?.heard) ? { heard: named(value.heard) } : {}),
		defaultVoice: there ? voice : "",
		defaultLanguage: language,
		qwen:
			Array.isArray(qwen?.voices) && Array.isArray(qwen.languages)
				? {
						voices: qwen.voices.map(({ id, name, made, language: recorded }) => ({
							id: String(id),
							name: String(name),
							made: made === true,
							language: typeof recorded === "string" ? recorded : "",
						})),
						languages: named(qwen.languages),
						defaultLanguage: String(qwen.defaultLanguage),
					}
				: null,
	};
}

/** Asks the service for `path` with its token; its answer, or the refusal in its words. */
async function told(speech: SpeechAddress, path: string, init: RequestInit, ctx: Ctx): Promise<Response> {
	const reply = await withToken(speech, ctx, (token) =>
		fetch(`${speech.url}${path}`, {
			...init,
			headers: { ...init.headers, Authorization: `Bearer ${token}` },
			signal: AbortSignal.timeout(MAKING_MS),
		}),
	);
	if (reply.ok) return reply;
	const said = (await reply.json().catch(() => null)) as { error?: unknown; message?: unknown } | null;
	throw new SpeechRefusal(String(said?.error ?? said?.message ?? `HTTP ${reply.status}`), reply.status);
}

/** What the speech server answered instead of doing it. */
export class SpeechRefusal extends Error {
	readonly status: number;
	constructor(message: string, status: number) {
		super(message);
		this.status = status;
	}
}

/** What a recording (a WAV file) says. */
export async function transcriptOf(speech: SpeechAddress, audio: Uint8Array, ctx: Ctx): Promise<string> {
	const reply = await told(speech, "/transcribe", { method: "POST", body: new Uint8Array(audio) }, ctx);
	return String(((await reply.json()) as { text?: unknown }).text ?? "");
}

/** What ends an utterance on this Pi, live. */
export function endsNow(
	self: Pick<Self, "liveQuery" | "derive">,
	store: Reference<typeof VoiceStore>,
): Watchable<Ends> {
	return self.derive([self.liveQuery(store.endings.all, {}, { first: 1 })], ([{ rows }]) => rows[0]?.ends ?? "pause");
}

/** What speaks for `speech`, from the rows of all: its own choice, else Global's (`pi`). */
export function speakerOf(
	rows: readonly (Speaker & { readonly speech: string })[],
	speech: string,
	pi: string,
): Speaker | null {
	const row = rows.find((each) => each.speech === speech) ?? rows.find((each) => each.speech === pi);
	return row === undefined ? null : { model: row.model, supertonic: row.supertonic, qwen: row.qwen };
}

/** Makes a voice of a recording (a WAV file in base64) of somebody saying `text`, and has it speak: its id. */
export async function makeVoice(
	speech: SpeechAddress,
	voice: { readonly name: string; readonly text: string; readonly audio: string },
	ctx: Ctx,
): Promise<string> {
	const headers = { "Content-Type": "application/json" };
	const reply = await told(speech, "/voices", { method: "POST", headers, body: JSON.stringify(voice) }, ctx);
	const { id } = (await reply.json()) as { id: string };
	await (await ctx.get(VoiceStore, {})).speak({ speech: speech.speech, model: "qwen", voice: id }, ctx);
	await (await ctx.get(ServiceState, {})).refresh(ctx);
	return id;
}

/** The speech service, for a person who may manage it; else refused. */
export async function managedBy(ctx: Ctx): Promise<SpeechId> {
	// As the caller: the kind has Manage's `setOwn` only for whoever may manage it.
	const store = await ctx.get(VoiceStore, {});
	const thing = (await store.speeches.all.page({}, 1, ctx)).items[0]?.speech as SpeechId | undefined;
	const ref = thing && (await ctx.get(SpeechKind.contract, { workspace: PI_WORKSPACE, thing }).catch(() => undefined));
	const { kind } = (ctx.principal as PiRoamPrincipal | undefined) ?? {};
	if (thing === undefined || ref?.setOwn === undefined || kind !== "person")
		throw forbidden("badlogic.voice: this needs Manage on the speech service");
	return thing;
}

/** Deletes a voice at the speech server; one that is gone already is as good. */
async function deleteVoice(speech: SpeechAddress, voice: string, ctx: Ctx): Promise<void> {
	await told(speech, `/voices/${encodeURIComponent(voice)}`, { method: "DELETE" }, ctx).catch((error: unknown) => {
		if (!(error instanceof SpeechRefusal && error.status === 404)) throw error;
	});
}

/** Whether `principal` may send to session `session`'s agent (Send on its agent thing), as its answer is now. */
export async function maySend(session: SessionId, principal: PiRoamPrincipal, ctx: Ctx): Promise<boolean> {
	const access = await ctx.get(SessionAccess, { session, callerKey: callerKey(principal) });
	const watched = await access.answer.watch(ctx);
	const answer = watched.value;
	await watched.stop();
	return answer?.ticks.includes("send") ?? false;
}

/** `parts` without the system's words (paths and all): only for whoever may do something about it. */
const withoutProblems = ({ parakeet, supertonic, qwen }: PartStates): PartStates => ({
	parakeet: { ...parakeet, problem: null },
	supertonic: { ...supertonic, problem: null },
	qwen: { ...qwen, problem: null },
});

/** The refusal of anyone but a signed-in person. */
const NOT_PERSON = deny("badlogic.voice: voice mode is a signed-in person's");

/** Serves the Speech service kind, `ServiceState` and `VoiceService` on `host`. */
export function serveSpeech(host: FacetHost<PiRoamPrincipal>): void {
	host.serve(ServiceState, (_params, self) => {
		const configured = self.writable(false);
		const voices = self.writable<Voices | null>(null);
		const failure = self.writable<ServiceFailure | null>(null);
		const version = self.writable<string | null>(null);
		const parts = self.writable<PartStates | null>(null);
		// Asks run one after another; one asked while one runs asks once more after it.
		let running: Promise<void> | undefined;
		let again = false;
		const ask = async (ctx: Ctx): Promise<void> => {
			do {
				again = false;
				const speech = await currentSpeech(ctx);
				const found = speech === undefined ? NOTHING : await askService(speech, ctx);
				voices.set(found.voices);
				parts.set(found.parts);
				failure.set(found.failure);
				version.set(found.version);
				// One that is only silent now keeps the microphone: it comes back.
				configured.set(speech !== undefined && (found.failure === null || found.failure.kind === "unreachable"));
			} while (again);
		};
		const refresh = async (ctx: Ctx): Promise<null> => {
			if (running !== undefined) {
				again = true;
				await running;
				return null;
			}
			running = ask(ctx).finally(() => {
				running = undefined;
			});
			await running;
			return null;
		};
		// The one run here comes and goes: asked again at each change.
		const own = self.get(OwnSpeech, {});
		const store = self.get(VoiceStore, {});
		const chosenRows = self.liveQuery(store.own.all, {}, { first: 1 });
		const setups = self.liveQuery(store.setups.all, {}, { first: 1 });
		const addresses = self.liveQuery(store.speeches.all, {}, { first: 1 });
		const busyNow = (now: PartStates | null) => now !== null && isBusy(now);
		const doing = self.derive([own.progress, parts], ([{ phase }, now]) => `${phase} ${busyNow(now)}`);
		self.onLive(async (ctx) => {
			for (;;) {
				const { phase } = own.progress.value;
				await refresh(ctx);
				const before = `${phase} ${busyNow(parts.value)}`;
				// A download elsewhere, or of one more part here, is looked at again; `until` ends with the wait.
				const busy = failure.value?.kind === "models" ? MODELS_MS : busyNow(parts.value) ? BUSY_MS : 0;
				const wait = busy > 0 ? AbortSignal.timeout(busy) : undefined;
				const within = wait && ctx.abortSignal ? AbortSignal.any([wait, ctx.abortSignal]) : wait;
				await until(doing, (now) => now !== before, within ? withAbortSignal(within, ctx) : ctx).catch(
					(error: unknown) => {
						if (!wait?.aborted || ctx.abortSignal?.aborted) throw error;
					},
				);
			}
		});
		return {
			configured: self.derive([configured], ([value]) => value),
			voices: self.derive([voices], ([value]) => value),
			// While this machine's server can't be asked for anything yet, its keeper tells.
			parts: self.derive(
				[parts, own.parts, chosenRows, setups, addresses],
				([asked, mine, on, set, at]) => asked ?? (whereOf(on.rows, set.rows, at.rows, true).own ? mine : NO_PARTS),
			),
			failure: self.derive([failure], ([value]) => value),
			version: self.derive([version], ([value]) => value),
			setup: self.derive(
				[chosenRows, setups, addresses, own.progress, configured],
				([on, set, at, progress, usable]) =>
					setupOf(whereOf(on.rows, set.rows, at.rows, progress.supported), progress, usable),
			),
			refresh,
		};
	});

	host.serve(
		VoiceService,
		(_params, principal, _admitted, self) => {
			const state = self.get(ServiceState, {});
			const store = self.get(VoiceStore, {});
			const own = self.get(OwnSpeech, {});
			const signIns = self.get(SignIns, {});
			// A service that didn't answer is asked again whenever someone starts looking.
			self.onLive(async (ctx) => {
				if (state.failure.value !== null) await state.refresh(ctx);
			});
			const manage = self.derive([givesTo(self, PI_WORKSPACE, callerOfPrincipal(principal))], ([answers]) =>
				Object.values(answers).some(
					(answer) => answer?.kind === SpeechKind.name && answer.ticks.includes("manage"),
				),
			);
			const person = principal.kind === "person" ? principal.person : "";
			const speakers = self.liveQuery(store.speakers.all, {}, { first: MOST });
			const addresses = self.liveQuery(store.speeches.all, {}, { first: 1 });
			/** Asks the speech server for something about its parts, for a person who may manage the service. */
			const change = async (path: string, method: string, ctx: Ctx, body?: unknown) => {
				await managedBy(ctx);
				const speech = await usableSpeech(ctx);
				if (speech === undefined) throw forbidden("badlogic.voice: the speech service isn't ready");
				console.log(`[badlogic.voice] ${method} ${path}, asked by ${person}`);
				const headers = { "Content-Type": "application/json" };
				await told(speech, path, { method, headers, body: body === undefined ? null : JSON.stringify(body) }, ctx);
				await state.refresh(ctx);
				return null;
			};
			/** Whether it runs on this machine. */
			const isHere = async (ctx: Ctx): Promise<boolean> => {
				const first = async <T>(rows: { page(args: object, limit: number, ctx: Ctx): Promise<{ items: T[] }> }) =>
					(await rows.page({}, 1, ctx)).items;
				const [ran, setups, addresses] = [store.own.all, store.setups.all, store.speeches.all];
				const { supported } = own.progress.value;
				return whereOf(await first(ran), await first(setups), await first(addresses), supported).own;
			};
			return {
				configured: state.configured,
				voices: state.voices,
				speaker: self.derive([speakers, addresses], ([{ rows }, { rows: at }]) =>
					speakerOf(rows, at[0]?.speech ?? "", ""),
				),
				ends: endsNow(self, store),
				parts: self.derive([state.parts, manage], ([now, may]) => (may ? now : withoutProblems(now))),
				download: async ({ parts }, ctx) => {
					const speech = await managedBy(ctx);
					const wanted = chosen([...parts, ...presentIn(state.parts.value)]);
					if (wanted.length === 0) throw forbidden("badlogic.voice: at least one speech engine is needed");
					if (!(await isHere(ctx))) return change("/models/download", "POST", ctx, { parts: wanted });
					const ready = own.progress.value.phase === "ready";
					console.log(`[badlogic.voice] downloads ${wanted.join(", ")}, asked by ${person}`);
					await store.accept({ speech, by: person, parts: wanted }, ctx);
					await own.choose({ parts: wanted }, ctx);
					if (ready) return change("/models/download", "POST", ctx, { parts: wanted });
					await own.tryAgain(ctx);
					await state.refresh(ctx);
					return null;
				},
				measureQwen: (ctx) => change("/models/qwen/download", "POST", ctx),
				acceptQwen: (ctx) => change("/models/qwen/accept", "POST", ctx),
				remove: async ({ parts }, ctx) => {
					const speech = await managedBy(ctx);
					const here = await isHere(ctx);
					const left = chosen(presentIn(state.parts.value).filter((part) => !parts.includes(part as never)));
					if (left.length > 0) {
						if (here) {
							await store.want({ speech, by: person, parts: left }, ctx);
							await own.choose({ parts: left }, ctx);
						}
						for (const part of parts) await change(`/models/${part}`, "DELETE", ctx);
						return null;
					}
					if (!here) throw forbidden("badlogic.voice: one speech engine stays on the other machine");
					const { phase } = own.progress.value;
					if (phase === "starting" || phase === "downloading")
						throw forbidden("badlogic.voice: nothing can be removed while it downloads or the server starts");
					console.log(`[badlogic.voice] everything downloaded is removed, asked by ${person}`);
					// First the acceptance: from here on nothing starts it again, and everyone's voice mode ends.
					await store.forget({ speech }, ctx);
					await own.removeModels(ctx);
					await state.refresh(ctx);
					return null;
				},
				removeVoice: async ({ voice }, ctx) => {
					await managedBy(ctx);
					const speech = await usableSpeech(ctx);
					if (speech === undefined) throw forbidden("badlogic.voice: the speech service isn't ready");
					console.log(`[badlogic.voice] a voice is deleted, asked by ${person}`);
					await deleteVoice(speech, voice, ctx);
					await state.refresh(ctx);
					return null;
				},
				failure: state.failure,
				version: state.version,
				// The system's words (paths and all) only for whoever may do something about it.
				setup: self.derive([state.setup, manage], ([now, may]) => (may ? now : { ...now, problem: null })),
				manage,
				stored: self.derive([own.stored, manage], ([bytes, may]) => (may ? bytes : 0)),
				refresh: (ctx) => state.refresh(ctx),
				roomUrl: async ({ session, conversation }, ctx) => {
					const signIn = signInOf(ctx);
					if (!(await maySend(session, principal, ctx)))
						throw forbidden("badlogic.voice: you may not send to this session's agent");
					const path = `${ROOM_PATH}/${session}/${conversation}`;
					return (await signIns.urlToken({ signIn, path }, ctx)) as { url: string };
				},
				startUrl: async (_args, ctx) =>
					(await signIns.urlToken({ signIn: signInOf(ctx), path: START_PATH }, ctx)) as { url: string },
			};
		},
		{ admit: (_params, principal) => constant(principal.kind === "person" ? allow({}) : NOT_PERSON) },
	);

	host.serve(
		SpeakerAt,
		({ workspace }, _principal, _admitted, self) => {
			const store = self.get(VoiceStore, {});
			const speakers = self.liveQuery(store.speakers.all, {}, { first: MOST });
			const addresses = self.liveQuery(store.speeches.all, {}, { first: 1 });
			// Nearest last: the place's own, or the next one above it.
			const { list } = self.get(ThingsList, { workspace, kind: SpeechKind.name, from: "" });
			return {
				speaker: self.derive([list, speakers, addresses], ([{ rows }, chosen, at]) =>
					speakerOf(chosen.rows, rows.findLast((row) => !row.hidden)?.thing ?? "", at.rows[0]?.speech ?? ""),
				),
			};
		},
		{ admit: (_params, principal) => constant(principal.kind === "person" ? allow({}) : NOT_PERSON) },
	);

	thingServer(host, SpeechKind, {
		implement: ({ thing, self }) => {
			const store = self.get(VoiceStore, {});
			const state = self.get(ServiceState, {});
			const own = self.get(OwnSpeech, {});
			const row = self.liveQuery(store.speeches.one, { speech: thing }, { first: 1 });
			const ownRow = self.liveQuery(store.own.one, { speech: thing }, { first: 1 });
			const setups = self.liveQuery(store.setups.all, {}, { first: 1 });
			const speaker = self.liveQuery(store.speakers.one, { speech: thing }, { first: 1 });
			// Only Global's has a row of its address, and a say in where the one server runs.
			const isGlobal = self.derive([row], ([{ rows }]) => rows.length > 0);
			const inGlobal = () => {
				if (!isGlobal.value) throw forbidden("badlogic.voice: where it runs is the Speech service's in Global");
			};
			return {
				global: () => isGlobal,
				speaker: () => self.derive([speaker], ([{ rows }]) => speakerOf(rows, thing, "")),
				choose: async ({ model, voice }, ctx) => {
					if (model !== null) await store.speak({ speech: thing, model, voice: voice ?? "" }, ctx);
					else await store.unspeak({ speech: thing }, ctx);
					return null;
				},
				ends: () => endsNow(self, store),
				setEnds: async ({ ends }, ctx) => {
					inGlobal();
					await store.end({ speech: thing, ends }, ctx);
					return null;
				},
				url: () => self.derive([row], ([{ rows }]) => rows[0]?.url ?? ""),
				tokenSet: () => self.derive([row], ([{ rows }]) => (rows[0]?.token ?? "") !== ""),
				own: () =>
					self.derive(
						[ownRow, setups, row, own.progress],
						([on, set, at, { supported }]) => whereOf(on.rows, set.rows, at.rows, supported).own,
					),
				asked: () => self.derive([ownRow], ([{ rows }]) => rows[0]?.on ?? false),
				ownProgress: () => self.derive([own.progress], ([value]) => value),
				setOwn: async ({ own: here }, ctx) => {
					inGlobal();
					await store.choose({ speech: thing, here }, ctx);
					if (here) await own.tryAgain(ctx);
					await state.refresh(ctx);
					return null;
				},
				setUrl: async ({ url }, ctx) => {
					inGlobal();
					await store.setSpeech({ speech: thing, url: normalizeUrl(url), token: null }, ctx);
					await state.refresh(ctx);
					return null;
				},
				setToken: async ({ token }, ctx) => {
					inGlobal();
					await storeToken(thing, token.trim(), ctx);
					await state.refresh(ctx);
					return null;
				},
				tokenDrop: async () => {
					inGlobal();
					const nonce = randomBytes(24).toString("base64url");
					const expiresAt = Date.now() + DROP_MS;
					drops.set(nonce, { speech: thing, expiresAt });
					return { path: `${TOKEN_PATH}/${nonce}`, expiresAt: expiresAt as never };
				},
			};
		},
		// Older holders bind: later versions only added members.
		accepts: { 1: {}, 2: {}, 3: {}, 4: {} },
		making: async ({ thing, workspace }, ctx) => {
			// One in another place only chooses what speaks there.
			if (workspace !== (await (await ctx.get(Things, {})).pi({}, ctx))) return;
			await (await ctx.get(VoiceStore, {})).setSpeech({ speech: thing, url: null, token: null }, ctx);
		},
		deleted: async (thing, ctx) => {
			await (await ctx.get(VoiceStore, {})).clearSpeech({ speech: thing }, ctx);
		},
	});
}

/** The calling sign-in, not the object's principal: one object serves every sign-in of the person. */
function signInOf(ctx: Ctx) {
	const signedIn = ctx.principal as PiRoamPrincipal | undefined;
	if (signedIn?.kind !== "person" || signedIn.signIn === undefined)
		throw forbidden("badlogic.voice: the voice room needs a person's sign-in");
	return signedIn.signIn;
}
