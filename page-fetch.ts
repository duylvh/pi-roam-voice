// The page's own requests to voice mode's routes, as the signed-in person (the sign-in's token from the page's
// storage, as the base's requests carry it): a voice's sample, played one at a time, and the voice log.

import { reportError, SIGN_IN_STORAGE } from "@earendil-works/pi-roam/v1";
import { useSyncExternalStore } from "react";
import type { ResolvedVoice } from "./choice.ts";
import { LOG_PATH, SAMPLE_PATH, TRANSCRIPT_PATH, VOICE_PATH } from "./contract.ts";
import { base64Of } from "./recording.ts";
import type { LogBatch } from "./voice/protocol.ts";

/** The headers that sign a request in as the page's person. */
function signedIn(): Record<string, string> {
	const token = localStorage.getItem(SIGN_IN_STORAGE) ?? "";
	return token === "" ? {} : { Authorization: `Bearer ${token}` };
}

/** The sample playing now, stopped by the next. */
let playing:
	| { readonly voice: string; readonly context: AudioContext; source: AudioBufferSourceNode | undefined }
	| undefined;

const followers = new Set<() => void>();
const told = () => {
	for (const follow of followers) follow();
};

/** The voice whose sample plays, or is on its way. */
export const useSample = () =>
	useSyncExternalStore(
		(follow) => {
			followers.add(follow);
			return () => followers.delete(follow);
		},
		() => playing?.voice,
	);

/** Plays `voice`'s sample (the one before stopped); call in a tap, so the browser lets it play. */
export function playSample(voice: ResolvedVoice): void {
	stopSample();
	const context = new AudioContext();
	void context.resume().catch(() => {});
	const mine: NonNullable<typeof playing> = {
		voice: voice.voice,
		context,
		source: undefined,
	};
	playing = mine;
	told();
	const query = new URLSearchParams({
		voice: voice.voice,
		speed: String(voice.speed),
		language: voice.language ?? "en",
	});
	fetch(`${SAMPLE_PATH}?${query}`, { headers: signedIn() })
		.then(async (reply) => {
			if (!reply.ok) throw new Error(`HTTP ${reply.status}`);
			const buffer = await context.decodeAudioData(await reply.arrayBuffer());
			if (playing !== mine) return;
			const source = context.createBufferSource();
			source.buffer = buffer;
			source.connect(context.destination);
			source.onended = () => {
				if (playing === mine) stopSample();
			};
			mine.source = source;
			source.start();
		})
		.catch((error: unknown) => {
			if (playing === mine) stopSample();
			reportError("badlogic.voice: a voice's sample", error);
		});
}

/** Stops the sample playing, if any. */
export function stopSample(): void {
	const was = playing;
	playing = undefined;
	if (was === undefined) return;
	told();
	try {
		was.source?.stop();
	} catch {}
	void was.context.close().catch(() => {});
}

/** What a request about a recording answers; its refusal in the server's words. */
async function answerOf<T>(path: string, body: BodyInit, type: string): Promise<T> {
	const headers = { ...signedIn(), "Content-Type": type };
	const reply = await fetch(path, { method: "POST", headers, body });
	const said = (await reply.json().catch(() => null)) as (T & { error?: unknown }) | null;
	if (!reply.ok || said === null) throw new Error(String(said?.error ?? `HTTP ${reply.status}`));
	return said;
}

/** What `audio` (a WAV file) says. */
export async function transcribe(audio: Uint8Array<ArrayBuffer>): Promise<string> {
	return (await answerOf<{ text: string }>(TRANSCRIPT_PATH, audio, "audio/wav")).text;
}

/** Makes the person a voice of `audio` (a WAV file) of somebody saying `text`: its id. */
export async function makeVoice(voice: {
	readonly name: string;
	readonly text: string;
	readonly audio: Uint8Array;
}): Promise<string> {
	const body = JSON.stringify({ ...voice, audio: base64Of(voice.audio) });
	return (await answerOf<{ voice: string }>(VOICE_PATH, body, "application/json")).voice;
}

/** How long the server may take to answer a batch of the log. */
const LOG_MS = 15_000;

/** Sends a batch of the voice log to the server's log (`keepalive`: a batch sent as the page goes still arrives). */
export async function sendLog(batch: LogBatch): Promise<void> {
	const reply = await fetch(LOG_PATH, {
		method: "POST",
		headers: { ...signedIn(), "Content-Type": "application/json" },
		body: JSON.stringify(batch),
		keepalive: true,
		// One that never comes back would keep all later ones waiting.
		signal: AbortSignal.timeout(LOG_MS),
	});
	// A refusal is final; a server error is tried again.
	if (reply.status >= 500) throw new Error(`HTTP ${reply.status}`);
}
