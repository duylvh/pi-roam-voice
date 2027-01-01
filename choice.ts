// What speaks for whom: the model and the voice are the Pi's, chosen by who manages it; the language and the speed are the
// person's. What of it the speech server doesn't have falls back to what it has.

import { type Ends, type Model, QWEN, type Speaker, type Speaking, type VoiceChoice, type Voices } from "./contract.ts";
import type { UtteranceEnd } from "./voice/protocol.ts";

/** The speed a person who chose none hears (Supertonic's default). */
export const DEFAULT_SPEED = 1.05;

/** The speeds offered. */
export const SPEEDS = [0.8, 0.9, 1, 1.05, 1.1, 1.2, 1.3, 1.5] as const;

/** The pauses offered (seconds). */
export const PAUSES = [0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.5, 2] as const;

/** The longest pauses offered where the Pi hears when somebody has finished (seconds). */
export const LONGEST = [1, 1.2, 1.5, 2] as const;

/** What ends an utterance (the room's `vad`): a person's pause, or that it sounds finished and their longest one. */
export const endOf = (ends: Ends, pause: number, longest: number): UtteranceEnd =>
	ends === "smart" ? { silence: longest, turn: true, fixed: pause } : { silence: pause, turn: false };

/** What the room and the sample route are given. */
export type ResolvedVoice = { voice: string; speed: number; language?: string };

type Named = { readonly id: string; readonly name: string };

/** A model's voices, languages and first voice; none while it can't be used. */
export function offerOf(voices: Voices | null | undefined, model: Model) {
	if (voices === null || voices === undefined) return undefined;
	if (model === "qwen") return voices.qwen ?? undefined;
	return voices.voices.length === 0 ? undefined : voices;
}

type Offer = ReturnType<typeof offerOf>;

/** The language a voice was recorded in; "" where that isn't known. */
export const languageOf = (offer: Offer, voice: string): string => {
	const found = offer?.voices.find(({ id }) => id === voice);
	return found !== undefined && "language" in found ? String(found.language) : "";
};

/** The voices recorded in `language` (`""`: those whose language isn't known). */
export const inLanguage = (offer: Offer, language: string) =>
	(offer?.voices ?? []).filter(({ id }) => languageOf(offer, id) === language);

/** The voice `model` speaks in: the one chosen for it, while it is there, else its first; "" when it has none. */
export function voiceOf(voices: Voices | null | undefined, speaker: Speaker | null, model: Model): string {
	const all: readonly Named[] = offerOf(voices, model)?.voices ?? [];
	const chosen = speaker?.[model] ?? "";
	return all.some(({ id }) => id === chosen) ? chosen : (all[0]?.id ?? "");
}

/** The model that speaks: the one chosen, unless only the other one has a voice. */
export function modelOf(voices: Voices | null | undefined, speaker: Speaker | null): Model {
	const model = speaker?.model ?? "supertonic";
	const other = model === "qwen" ? "supertonic" : "qwen";
	return voiceOf(voices, speaker, model) === "" && voiceOf(voices, speaker, other) !== "" ? other : model;
}

/** A person's speed and language: as chosen, or with the voice they once had of their own. */
export const speakingOf = (speaking: Speaking | null, old: VoiceChoice | null): Speaking => ({
	speed: speaking?.speed ?? old?.speed ?? DEFAULT_SPEED,
	...((speaking ?? old)?.language === undefined ? {} : { language: (speaking ?? old)?.language }),
});

/** What a person hears. Before the server's offer is known: as it was chosen. */
export function resolved(
	voices: Voices | null | undefined,
	speaker: Speaker | null,
	{ speed, language }: Speaking,
): ResolvedVoice {
	if (voices === null || voices === undefined)
		return { voice: speaker?.[speaker.model] ?? "", speed, ...(language === undefined ? {} : { language }) };
	const model = modelOf(voices, speaker);
	const offer = offerOf(voices, model);
	return {
		voice: voiceOf(voices, speaker, model),
		speed,
		language: offer?.languages.some(({ id }) => id === language) ? language! : (offer?.defaultLanguage ?? "en"),
	};
}

/** The language to hear, while the server has it: else Parakeet (`undefined`). */
export function heardOf(voices: Voices | null | undefined, heard: string | null): string | undefined {
	return voices?.heard?.find(({ id }) => id === heard)?.id;
}

/** Who manages the Pi and had a voice of their own before: what it makes of the Pi's, where nobody chose yet. */
export function adopted(voices: Voices | null, speaker: Speaker | null, old: VoiceChoice | null) {
	if (speaker !== null || old === null) return undefined;
	const model: Model = old.engine === QWEN ? "qwen" : "supertonic";
	const there = offerOf(voices, model)?.voices.some(({ id }) => id === old.voice);
	return there ? { model, voice: old.voice } : undefined;
}

/** The languages for the picker: English and Deutsch first, then the server's order. */
export function languagesOf(offer: { readonly languages: readonly Named[] } | undefined): Named[] {
	const all = offer?.languages ?? [];
	const first = ["en", "de"].flatMap((id) => all.filter((option) => option.id === id));
	return [...first, ...all.filter((option) => !first.includes(option))];
}
