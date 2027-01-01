// What this page's person hears, and has the agent read answers in (`resolved`): the Pi's model and voice, their own speed
// and language.

import { usePreference } from "@earendil-works/pi-roam/v1/web/preferences";
import { useMemo } from "react";
import { speakingOf } from "./choice.ts";
import { type Speaking, SpeakingPreference, VoicePreference } from "./contract.ts";

/** The person's speed and language, and what changes them. */
export function useSpeaking() {
	const [own, set] = usePreference(SpeakingPreference);
	const [old] = usePreference(VoicePreference);
	const speaking: Speaking = useMemo(() => speakingOf(own, old), [own, old]);
	return { speaking, old, set };
}
