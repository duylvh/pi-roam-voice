// A person's voice against the speech server's offer: which voice and language a choice means when the server has it
// no longer (its defaults fill in), and how the Voice section lists them.

import type { VoiceChoice, Voices } from "./contract.ts";

/** The speed a person who chose no voice hears (Supertonic's default). */
export const DEFAULT_SPEED = 1.05;

/** The speeds offered. */
export const SPEEDS = [0.8, 0.9, 1, 1.05, 1.1, 1.2, 1.3, 1.5] as const;

/** The pauses offered (seconds). */
export const PAUSES = [0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.5, 2] as const;

/** What the room and the sample route are given. */
export type ResolvedVoice = { voice: string; speed: number; language?: string };

/**
 * What a choice means: its voice and language while the server has them, else the server's defaults (also for a voice
 * saved by a version that had other engines). Without the server's offer yet: as chosen.
 */
export function resolved(voices: Voices | null | undefined, choice: VoiceChoice | null): ResolvedVoice {
	const speed = choice?.speed ?? DEFAULT_SPEED;
	const has = (list: readonly { id: string }[], id: string | undefined) => list.some((each) => each.id === id);
	const voice = choice?.voice ?? "";
	const language = choice?.language;
	if (voices === null || voices === undefined)
		return { voice, speed, ...(language === undefined ? {} : { language }) };
	return {
		voice: has(voices.voices, voice) ? voice : voices.defaultVoice,
		speed,
		language: language !== undefined && has(voices.languages, language) ? language : voices.defaultLanguage,
	};
}

/** The language to hear, while the server has it: else Parakeet (`undefined`). */
export function heardOf(voices: Voices | null | undefined, heard: string | null): string | undefined {
	return voices?.heard?.find(({ id }) => id === heard)?.id;
}

/** The languages for the picker: English and Deutsch first, then the server's order. */
export function languagesOf(voices: Voices | null): { id: string; name: string }[] {
	const all = voices?.languages ?? [];
	const first = ["en", "de"].flatMap((id) => all.filter((option) => option.id === id));
	return [...first, ...all.filter((option) => !first.includes(option))];
}
