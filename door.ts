// The door to speech for other plugins' server code (`contract.server.ts`): the Speech service that counts at a place, one
// of the place's own, and a voice room that speaks as the service says, also after somebody chose again.

import {
	type Ctx,
	contribute,
	type FacetHost,
	idOf,
	type PiRoamPrincipal,
	ThingsList,
	until,
	type WorkspaceId,
	withAbortSignal,
} from "@earendil-works/pi-roam/v1";
import { makeThing, Things } from "@earendil-works/pi-roam/v1/server";
import { DEFAULT_SPEED, endOf, modelOf, resolved } from "./choice.ts";
import { type RoomPerson, type SpeechDoor, SpeechDoors } from "./contract.server.ts";
import {
	DEFAULT_PAUSE,
	type Ends,
	MAX_PAUSE,
	type Speaker,
	type SpeechId,
	SpeechKind,
	type Voices,
} from "./contract.ts";
import { voicePlugin } from "./plugin.ts";
import { endsNow, ServiceState, type SpeechAddress, speakerOf, usableSpeech, withToken } from "./speech.ts";
import { MOST, VoiceStore } from "./store.ts";
import type { RoomCommand } from "./voice/protocol.ts";

/** How long a new Speech service waits for the server to start before it speaks as Global's. */
const START_MS = 30_000;

/** A room the door opened, while its socket lives: whose service speaks in it, in which language, and what it was told. */
type Open = {
	readonly socket: WebSocket;
	readonly speech: SpeechId;
	readonly language: string;
	readonly told: Map<string, string>;
};
const open = new Set<Open>();

/** Tells `room` something, unless that is what it heard last. */
function tell({ socket, told }: Open, command: RoomCommand): void {
	const text = JSON.stringify(command);
	if (socket.readyState !== WebSocket.OPEN || told.get(command.type) === text) return;
	told.set(command.type, text);
	socket.send(text);
}

/** Has `room` listen and speak as this Pi and its service say now. */
function configure(room: Open, voices: Voices | null, speaker: Speaker | null, ends: Ends): void {
	// Who opened it has no settings of a person for the pauses.
	tell(room, { type: "vad", ...endOf(ends, DEFAULT_PAUSE, MAX_PAUSE) });
	const as = resolved(voices, speaker, { speed: DEFAULT_SPEED, language: room.language });
	if (as.voice !== "") tell(room, { type: "config", ...as });
}

/** Serves the door on `host`, and keeps the rooms it opened speaking as chosen. */
export function serveDoor(host: FacetHost<PiRoamPrincipal>): void {
	host.serve(SpeechDoors, { compose: (table) => table[0]?.value });
	contribute(host, voicePlugin.id("door-rooms"), (self) => {
		const state = self.get(ServiceState, {});
		const store = self.get(VoiceStore, {});
		const speakers = self.liveQuery(store.speakers.all, {}, { first: MOST });
		const addresses = self.liveQuery(store.speeches.all, {}, { first: 1 });
		const now = self.derive(
			[state.voices, speakers, addresses, endsNow(self, store)],
			([voices, { rows }, { rows: at }, ends]) => ({ voices, rows, pi: at[0]?.speech ?? "", ends }),
		);
		// Rooms hear a new choice while they are open.
		self.onLive(async (ctx) => {
			for (;;) {
				const at = now.value;
				for (const room of open) configure(room, at.voices, speakerOf(at.rows, room.speech, at.pi), at.ends);
				await until(now, (next) => next !== at, ctx);
			}
		});
	});
}

/** What speaks for `speech` now. */
async function speakingAt(speech: SpeechId, ctx: Ctx) {
	const store = await ctx.get(VoiceStore, {});
	const state = await ctx.get(ServiceState, {});
	// The first look asks the server.
	if (state.voices.value === null) await state.refresh(ctx);
	const [rows, pi] = [await store.speakers.all.page({}, MOST, ctx), await store.speeches.all.page({}, 1, ctx)];
	return { state, voices: state.voices.value, speaker: speakerOf(rows.items, speech, pi.items[0]?.speech ?? "") };
}

/** The door: the server facet contributes it. */
export const DOOR: SpeechDoor = {
	at: (workspace, ctx) => speechAt(workspace, ctx),
	look: async (speech, ctx) => {
		const { state, voices, speaker } = await speakingAt(speech, ctx);
		const ready = state.setup.value.state === "ready" && voices !== null;
		return { state: state.setup.value.state, model: ready ? modelOf(voices, speaker) : null };
	},
	give: async ({ workspace, language, by }, ctx) => {
		const store = await ctx.get(VoiceStore, {});
		// One a person made there is the place's own already.
		const own = await speechAt(workspace, ctx, "here");
		if (own !== undefined) return own;
		const things = await ctx.get(Things, {});
		const made = await makeThing(
			things,
			SpeechKind,
			{ workspace, name: "Speech service", input: {}, by, key: `place:${workspace}` },
			ctx,
		);
		const { state } = await speakingAt(made.thing, ctx);
		// Asked as the Pi starts, its server may still be starting: what it has shows once it runs.
		if (state.setup.value.state === "starting")
			await until(
				state.setup,
				(now) => now.state !== "starting",
				withAbortSignal(AbortSignal.timeout(START_MS), ctx),
			).catch(() => undefined);
		const { voices } = await speakingAt(made.thing, ctx);
		const chosen = (await store.speakers.one.page({ speech: made.thing }, 1, ctx)).items.length > 0;
		const voice = voices?.qwen?.voices.find((each) => each.language === language);
		if (!chosen && voice !== undefined)
			await store.speak({ speech: made.thing, model: "qwen", voice: voice.id }, ctx);
		return made.thing;
	},
	room: async (speech, room, person, ctx) => {
		const address = await usableSpeech(ctx);
		if (address === undefined) return undefined;
		const socket = await openRoom(address, room, person, ctx);
		const { voices, speaker } = await speakingAt(speech, ctx);
		const store = await ctx.get(VoiceStore, {});
		const one: Open = { socket, speech, language: person.language, told: new Map() };
		open.add(one);
		socket.addEventListener("close", () => open.delete(one));
		const ends = (await store.endings.all.page({}, 1, ctx)).items[0]?.ends ?? "pause";
		const first = () => configure(one, voices, speaker, ends);
		if (socket.readyState === WebSocket.OPEN) first();
		else socket.addEventListener("open", first, { once: true });
		return socket;
	},
};

/** The nearest Speech service shown at `workspace` (`here`: living there, shown or not), read as the server. */
async function speechAt(workspace: WorkspaceId, ctx: Ctx, from: "" | "here" = ""): Promise<SpeechId | undefined> {
	const things = await ctx.get(ThingsList, { workspace, kind: SpeechKind.name, from });
	// The list is sent only while followed: one look, then let go.
	const listed = await things.list.watch(ctx);
	const nearest = listed.value.rows.findLast((row) => from === "here" || !row.hidden);
	await listed.stop();
	return nearest && idOf(SpeechKind, nearest);
}

/** The server's `/room`, as `person`, the room's owner; `quiet`: nothing will be said there, so no speech model is loaded. */
export function openRoom(
	speech: SpeechAddress,
	room: string,
	person: Pick<RoomPerson, "id" | "name">,
	ctx: Ctx,
	quiet = false,
): Promise<WebSocket> {
	return withToken(
		speech,
		ctx,
		async (token) =>
			// Node's WebSocket (undici) takes headers beside the protocols.
			new WebSocket(`${speech.url.replace(/^http/, "ws")}/room${quiet ? "?quiet=1" : ""}`, {
				headers: {
					Authorization: `Bearer ${token}`,
					"X-Room": room,
					"X-Participant-Id": person.id.replace(/[^A-Za-z0-9_-]/g, "").slice(0, 64) || "person",
					"X-Participant-Name": encodeURIComponent(person.name.slice(0, 64)),
					"X-Participant-Role": "owner",
				},
			} as unknown as string[]),
	);
}
