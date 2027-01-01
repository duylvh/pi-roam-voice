// The conversations whose voice mode or dictation is on in this tab, and how each was left: in the tab's own storage, so that voice mode
// goes on by itself after the plugin was replaced under the page and after the page was loaded again. Only turning it off
// forgets it; so does closing the tab.

import type { Left } from "./voice/engine.ts";

/** One conversation's: whether answers are read aloud (voice mode) or not (dictation), and how its engine was left. */
type Kept = { readonly speaks: boolean; readonly left?: Left | undefined };

const STORAGE = "badlogic.voice.on";

export class KeptVoices {
	#all: Map<string, Kept> | undefined;

	#read(): Map<string, Kept> {
		if (this.#all !== undefined) return this.#all;
		let stored: unknown;
		try {
			stored = JSON.parse(sessionStorage.getItem(STORAGE) ?? "[]");
		} catch {
			// No storage, or another shape: nothing was on.
		}
		this.#all = new Map(Array.isArray(stored) ? (stored as [string, Kept][]) : []);
		return this.#all;
	}

	#write(): void {
		try {
			sessionStorage.setItem(STORAGE, JSON.stringify([...this.#read()]));
		} catch {
			// Remembered in this page only.
		}
	}

	has(key: string): boolean {
		return this.#read().has(key);
	}

	/** Whether answers are read aloud there; undefined: nothing is on. */
	speaks(key: string): boolean | undefined {
		return this.#read().get(key)?.speaks;
	}

	/** How its engine was left. */
	left(key: string): Left | undefined {
		return this.#read().get(key)?.left;
	}

	set(key: string, speaks: boolean): void {
		this.#read().set(key, { speaks });
		this.#write();
	}

	/** Notes how the engine of `key` was left, while it is on. */
	leave(key: string, left: Left): void {
		const kept = this.#read().get(key);
		if (kept === undefined) return;
		this.#read().set(key, { ...kept, left });
		this.#write();
	}

	delete(key: string): void {
		if (this.#read().delete(key)) this.#write();
	}

	clear(): void {
		this.#read().clear();
		this.#write();
	}
}
