// What voice mode downloads, in parts a person ticks: the speech recognizer, always needed, and the speech engines, at least
// one. How far each is, read from the speech server's `GET /models`, and what they come to together.

import { checkValue } from "@earendil-works/pi-roam/v1";
import { PARTS, type Part, PartState, type PartStates, SPEAKERS } from "./contract.ts";

/** A part nothing is known of: no server answers, or an older one that has no such part. */
export const UNKNOWN: PartState = { state: "none", done: 0, total: 0, factor: 0, problem: null };
export const NO_PARTS: PartStates = { parakeet: UNKNOWN, supertonic: UNKNOWN, qwen: UNKNOWN };

/** A part's report as `PartState`; `UNKNOWN` for another shape. */
function partOf(answer: unknown): PartState {
	const { state, done, total, error, speed } = (answer ?? {}) as {
		[key in "state" | "done" | "total" | "error"]?: unknown;
	} & { speed?: { factor?: unknown } | null };
	const number = (value: unknown) => (typeof value === "number" && Number.isFinite(value) ? value : 0);
	const read = {
		state: state as PartState["state"],
		done: number(done),
		total: number(total),
		factor: number(speed?.factor),
		problem: typeof error === "string" ? error : null,
	};
	return checkValue(PartState, read) === undefined ? read : UNKNOWN;
}

/** `GET /models`' answer by part. A server older than the parts has the first two as one, and no Qwen. */
export function partsOf(answer: unknown): PartStates {
	const parts = (answer as { parts?: { [part in Part]?: unknown } } | null)?.parts;
	if (typeof parts !== "object" || parts === null) {
		const both = partOf(answer);
		return { parakeet: both, supertonic: { ...both, done: 0, total: 0 }, qwen: UNKNOWN };
	}
	return { parakeet: partOf(parts.parakeet), supertonic: partOf(parts.supertonic), qwen: partOf(parts.qwen) };
}

/** Whether the speech server can hear, and an engine is there (one this machine is too slow for, too: that is said). */
export const isUsable = ({ parakeet, supertonic, qwen }: PartStates): boolean =>
	parakeet.state === "ready" &&
	(supertonic.state === "ready" || ["ready", "slow", "unsupported"].includes(qwen.state));

/** Whether a part is on its way. */
export const isBusy = (parts: PartStates): boolean =>
	PARTS.some((part) => parts[part].state === "downloading" || parts[part].state === "checking");

/** The parts that are there, or on their way. */
export const presentIn = (parts: PartStates): Part[] =>
	PARTS.filter((part) => !["none", "missing", "failed", "unsupported"].includes(parts[part].state));

/** The bytes of `wanted` together, and why one of them failed. */
export function together(parts: PartStates, wanted: readonly Part[]) {
	const sum = (key: "done" | "total") => wanted.reduce((all, part) => all + parts[part][key], 0);
	const problem = wanted.map((part) => parts[part].problem).find((why) => why !== null) ?? null;
	return { done: sum("done"), total: sum("total"), problem };
}

/** `parts` in their order, each once, with the recognizer; none where no engine is among them. */
export function chosen(parts: readonly Part[]): Part[] {
	if (!SPEAKERS.some((part) => parts.includes(part))) return [];
	return PARTS.filter((part) => part === "parakeet" || parts.includes(part));
}
