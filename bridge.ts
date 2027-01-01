// A person's voice room on the server: `WS <ROOM_PATH>/<session>/<conversation>` (reached through a single-use address,
// `VoiceService.roomUrl`) bridged to the speech service's `/room` (pi-speech's, `voice/protocol.ts`).
// The page talks only to Pi; Pi signs in to the service with the token (from Secrets, never sent to a page) and tells
// it who is talking, from the request's person, never from the page.
//
// Each person has a room of their own per conversation (`p2-roam-<hash>`), where they are its owner: their voice is
// what the room says the agent's answers in, their microphone the room's only one. Their other tabs and devices join
// the same room (the room says a sentence asked twice once). The socket closes when the person may no longer send to
// the session's agent, when the service goes, or when the page goes.

import { createHash, randomUUID } from "node:crypto";
import {
	type Ctx,
	checkValue,
	contribute,
	type FacetHost,
	type PersonId,
	type PiRoamPrincipal,
	SessionId,
} from "@earendil-works/pi-roam/v1";
import { ConversationKey } from "@earendil-works/pi-roam/v1/harness";
import { callerKey, Http, type HttpRequest, People, SessionAccess } from "@earendil-works/pi-roam/v1/server";
import { MAX_SPEAK_TEXT, ROOM_PATH, START_PATH } from "./contract.ts";
import { openRoom } from "./door.ts";
import { writeLog } from "./page-log.ts";
import { voicePlugin } from "./plugin.ts";
import { usableSpeech } from "./speech.ts";

/** A browser's text commands the room takes (anything else is dropped): p2's voice protocol, the owner's. */
const COMMANDS = new Set(["reset", "vad", "config", "speak", "cancel", "hear"]);

/** The largest frame the page sends: 16 kHz PCM16 microphone frames are a few KB; a second of preroll 16 KB. */
const MAX_PAYLOAD = 64 * 1024;

/** Sockets one person may hold at once (tabs, devices and reconnects; more is abuse of the speech service). */
const MAX_SOCKETS = 6;

/** The close code the page reads as "no speech service yet" (`voice/engine.ts`, `UNSET_CODE`): it asks again later. */
const UNSET_CODE = 1013;

/** Open sockets per person. */
const open = new Map<string, number>();

/** Serves the voice room's socket on `host`. */
export function serveBridge(host: FacetHost<PiRoamPrincipal>): void {
	contribute(host, voicePlugin.id("bridge"), (self) => {
		self.contribute(Http, {
			sockets: {
				[`${ROOM_PATH}/:session/:conversation`]: {
					handler: (socket, request, ctx) => {
						const { session, conversation } = request.params;
						if (
							checkValue(SessionId, session) !== undefined ||
							checkValue(ConversationKey, conversation) !== undefined
						)
							return socket.close(1008, "Not a conversation");
						return bridge(socket, request, ctx, { session: session as SessionId, conversation: conversation! });
					},
				},
				// On the start page there is no session to share the room with: each connection has its own.
				[START_PATH]: { handler: (socket, request, ctx) => bridge(socket, request, ctx, undefined) },
			},
			maxPayload: MAX_PAYLOAD,
		});
	});
}

/** The service's room of `person` in `session`'s conversation `conversation` (its pattern: `^p2-[A-Za-z0-9_-]{3,160}$`). */
export function roomOf(session: string, conversation: string, person: string): string {
	const hash = createHash("sha256").update(`${session}/${conversation}/${person}`).digest("hex").slice(0, 40);
	return `p2-roam-${hash}`;
}

/** Bridges the page's `socket` to the person's room `at` a conversation, while they may send to the session's agent. */
async function bridge(
	socket: import("ws").WebSocket,
	request: HttpRequest,
	ctx: Ctx,
	at: { readonly session: SessionId; readonly conversation: string } | undefined,
): Promise<void> {
	const principal = ctx.principal as PiRoamPrincipal | undefined;
	if (principal?.kind !== "person") {
		socket.close(1008, "Not a person");
		return;
	}
	const person = principal.person;
	const count = open.get(person) ?? 0;
	if (count >= MAX_SOCKETS) {
		socket.close(1008, "Too many voice connections");
		return;
	}
	open.set(person, count + 1);
	let counted = true;
	const uncount = () => {
		if (!counted) return;
		counted = false;
		const left = (open.get(person) ?? 1) - 1;
		if (left > 0) open.set(person, left);
		else open.delete(person);
	};
	socket.on("close", uncount);

	// Send on the session's agent thing, followed while the socket lives: taken back, the room ends at once.
	let access:
		| Awaited<ReturnType<Awaited<ReturnType<typeof ctx.get<typeof SessionAccess>>>["answer"]["watch"]>>
		| undefined;
	try {
		if (at !== undefined) {
			const ref = await ctx.get(SessionAccess, { session: at.session, callerKey: callerKey(principal) });
			access = await ref.answer.watch(ctx);
		}
	} catch {
		socket.close(1008, "Not available");
		return;
	}
	const sends = (answer: { readonly ticks: readonly string[] } | null) => answer?.ticks.includes("send") ?? false;
	if (access !== undefined && !sends(access.value)) {
		void access.stop();
		socket.close(1008, "You may not send to this session's agent");
		return;
	}
	const speech = await usableSpeech(ctx);
	if (speech === undefined) {
		void access?.stop();
		socket.close(UNSET_CODE, "The speech service isn't set up, or isn't pi-speech: see Global's Settings");
		return;
	}
	const name = await personName(ctx, person);
	const quiet = request.query.get("quiet") === "1";
	const room = roomOf(at?.session ?? "start", at?.conversation ?? randomUUID(), person);
	const upstream = await openRoom(speech, room, { id: person, name }, ctx, quiet);
	upstream.binaryType = "arraybuffer";
	// Commands sent before the service answers wait for it (microphone frames are dropped: a few ms).
	const early: string[] = [];
	let closed = false;
	const close = (code = 1000, reason = "") => {
		if (closed) return;
		closed = true;
		void access?.stop().catch(() => {});
		uncount();
		try {
			socket.close(code, reason);
		} catch {}
		try {
			upstream.close();
		} catch {}
	};
	access?.start(async (call) => {
		if (call.kind === "value" && !sends(call.value)) close(1008, "Access ended");
	});
	upstream.addEventListener("open", () => {
		for (const command of early.splice(0)) upstream.send(command);
	});
	upstream.addEventListener("message", (event) => {
		if (socket.readyState !== socket.OPEN) return;
		if (typeof event.data === "string") socket.send(event.data);
		else socket.send(new Uint8Array(event.data as ArrayBuffer), { binary: true });
	});
	upstream.addEventListener("close", (event) =>
		close(1011, event.code === 1008 || event.code === 1013 ? event.reason.slice(0, 120) : "Speech service closed"),
	);
	upstream.addEventListener("error", () => close(1011, "Speech service unreachable or refused"));
	socket.on("message", (data, binary) => {
		if (binary) {
			// Microphone audio passes as it is (the service checks its size and rate).
			if (upstream.readyState === WebSocket.OPEN) upstream.send(new Uint8Array(data as Buffer));
			return;
		}
		const text = data.toString();
		const batch = logOf(text);
		if (batch !== undefined) {
			writeLog(person, batch);
			return;
		}
		if (!isCommand(text)) return;
		if (upstream.readyState === WebSocket.OPEN) upstream.send(text);
		else if (upstream.readyState === WebSocket.CONNECTING && early.length < 64) early.push(text);
	});
	socket.on("close", () => close());
}

/** The page's log lines, which come over this connection too and stay here (`page-log.ts`); undefined for anything else. */
export function logOf(text: string): unknown {
	if (!text.startsWith('{"type":"log"')) return undefined;
	try {
		return JSON.parse(text);
	} catch {
		return undefined;
	}
}

/** Whether `text` is a command the room takes from its owner (`COMMANDS`), a sentence no longer than the service's. */
export function isCommand(text: string): boolean {
	let command: { type?: unknown; text?: unknown };
	try {
		command = JSON.parse(text) as { type?: unknown; text?: unknown };
	} catch {
		return false;
	}
	if (typeof command !== "object" || command === null || typeof command.type !== "string") return false;
	if (!COMMANDS.has(command.type)) return false;
	return command.type !== "speak" || (typeof command.text === "string" && command.text.length <= MAX_SPEAK_TEXT);
}

/** The person's name, as the room knows them. */
async function personName(ctx: Ctx, person: PersonId): Promise<string> {
	try {
		const people = await ctx.get(People, {});
		const found = await people.persons.ofIds.page({ persons: [person] }, 1, ctx);
		return (found.items[0] as { name?: string } | undefined)?.name ?? "person";
	} catch {
		return "person";
	}
}
