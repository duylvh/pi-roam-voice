// Voice mode and dictation begun on the start page, before there is a session: the first words are sent with the page's own
// composer, which makes the session as Send does, and the running engine goes over to it with its microphone and its
// room, so nothing said meanwhile is lost. What the page's composer and the session's composer hand to each other.

import type { ConversationView } from "@earendil-works/pi-roam/v1/web";
import type { VoiceChat, VoiceEngine } from "./voice/engine.ts";

/** The start page's key where a conversation's stands. */
export const START = "start";

/** An engine on its way from the start page to the session its first words make. */
export type Moving = { readonly engine: VoiceEngine; readonly text: string };

/** How long the engine waits for its session after the start page went. */
const MOVE_MS = 20_000;

/** The one on its way, and who follows it. */
let moving: (Moving & { readonly timer: ReturnType<typeof setTimeout> }) | undefined;

/** Lets `engine` wait for the session that `text` makes; without one it stops. `changed` tells the page. */
export function moveOut(engine: VoiceEngine, text: string, changed: () => void): void {
	const timer = setTimeout(() => {
		moving = undefined;
		engine.stop();
		changed();
	}, MOVE_MS);
	moving = { engine, text, timer };
	changed();
}

/** The one on its way, for a session's composer that may be where it goes. */
export const movingNow = (): Moving | undefined => moving;

/** Takes it over. */
export function moveIn(): void {
	clearTimeout(moving?.timer);
	moving = undefined;
}

/** Whether `view` can be the session that `text` made: nobody said anything else there yet. */
export function isNew(view: ConversationView, text: string): boolean {
	return view.entries.every((entry) => {
		const message = entry.model?.[0];
		return message?.role !== "user" || JSON.stringify(message.content).includes(JSON.stringify(text).slice(1, -1));
	});
}

/** The start page's composer, as the engine's conversation: it takes the first words; what follows waits for the session. */
export class StartChat {
	/** The first words, once sent. */
	text: string | undefined;
	readonly #submit: (text: string) => void;

	constructor(submit: (text: string) => void) {
		this.#submit = submit;
	}

	get chat(): Omit<VoiceChat, "run"> | undefined {
		if (this.text !== undefined) return undefined;
		return {
			view: undefined,
			chatMode: false,
			agentName: "Pi",
			send: async (text) => {
				this.#submit(text);
				this.text = text;
			},
			stop: async () => ({ restored: [] }),
		};
	}
}
