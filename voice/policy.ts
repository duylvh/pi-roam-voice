// When the barge-in detector listens (the engine's rule, apart so it can be tested without a browser).
//
// Barge-in listens only while the agent's speech actually plays: then the microphone is buffered, and sound the
// playback does not explain streams the speaker to the room. While the agent only works (nothing plays) the
// microphone streams as usual. In both cases only words the room recognizes interrupt the agent (interruption.ts).

import type { BargeInPhase } from "./barge-in.ts";
import type { UtteranceEnd } from "./protocol.ts";

/** The phase pibot's detector is given: "speaking" only while speech plays, so it listens for barge-in only then. */
export function bargeInPhase(state: { hearing: boolean; playing: boolean }): BargeInPhase {
	if (state.hearing) return "hearing";
	return state.playing ? "speaking" : "listening";
}

/** An audio output as `enumerateDevices` lists it (its label is readable once the microphone is allowed). */
export type AudioOutput = { readonly kind: string; readonly deviceId: string; readonly label: string };

/** Output labels that are worn: no speaker the microphone can hear. */
const WORN = /head ?phones?|ear ?phones?|headset|ear ?buds?|airpods|in-ear|kopfh[oö]rer/i;

/**
 * Whether the microphone should run with the browser's echo canceller, for the outputs listed (the playback uses the
 * default one: Chrome's `default` entry, else the first). Off for headphones and earphones: there is no echo to
 * cancel, and Chrome's desktop canceller suppresses the speaker's own voice while the agent's speech plays, so talking
 * over it only worked close to the microphone. On for speakers and whenever the output is unknown (no labels yet, a
 * generic name): the barge-in detector's residual check then still sees through what is left of the echo.
 */
export function echoCancellationFor(devices: readonly AudioOutput[]): boolean {
	const outputs = devices.filter((device) => device.kind === "audiooutput");
	const used = outputs.find((device) => device.deviceId === "default") ?? outputs[0];
	return !(used && WORN.test(used.label));
}

/** How long after the agent's speech stopped the microphone may still hear it: the room, and the sound card's delay. */
export const ECHO_END_MS = 700;

/**
 * What ends an utterance now. While the agent speaks, a pause alone, though `ends` says that it sounds finished: the
 * agent's own words, heard back through a loudspeaker, sound finished after the first ("Sure."), and one or two words can't be
 * told from the speaker's (`isEcho`); up to the pause more of them follow, which can.
 */
export const endNow = (ends: UtteranceEnd, heard: boolean): UtteranceEnd =>
	ends.turn && heard ? { silence: ends.fixed ?? ends.silence, turn: false } : ends;
