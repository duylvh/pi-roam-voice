// The Voice section of the person's own settings (`?modal=pi.chrome.me/voice`): the language spoken to them, how fast, and
// the pause before what they said is sent (where the Pi hears when they have finished: the longest one), in every conversation and on every browser (preferences). What speaks, the model
// and its voice, is the whole Pi's (`models.tsx`).

import { Stack, Text } from "@earendil-works/elanor-react";
import { ErrorLine, PickRow, RowList, useAction, useHeld, useMessages } from "@earendil-works/pi-roam/v1/web";
import { usePreference } from "@earendil-works/pi-roam/v1/web/preferences";
import { heardOf, LONGEST, languagesOf, modelOf, offerOf, PAUSES, resolved, SPEEDS } from "./choice.ts";
import { HeardPreference, LongestPreference, PausePreference, type Speaking, VoiceService } from "./contract.ts";
import { messages } from "./messages.ts";
import { playSample } from "./page-fetch.ts";
import { useSpeaking } from "./speaking.ts";
import { useFailureText } from "./speech-failure.tsx";

/** What the section reads of the speech service. */
const SERVICE_READ = ["voices", "failure", "speaker", "ends"] as const;

/** The pick that is no language: Parakeet finds out. */
const ANY = "any";

/** The service's one object. */
const NO_PARAMS = {};

export function VoiceSection() {
	const { t } = useMessages(messages);
	const failureText = useFailureText();
	const service = useHeld(VoiceService, NO_PARAMS, SERVICE_READ);
	const { speaking, set } = useSpeaking();
	const fixed = usePreference(PausePreference);
	const longest = usePreference(LongestPreference);
	const [heard, setHeard] = usePreference(HeardPreference);
	const action = useAction();
	if (service.kind === "loading") return null;
	if (service.kind !== "ready") return <ErrorLine text={service.kind === "failed" ? service.error : service.why} />;
	const { voices, failure, speaker, ends } = service.held.data;
	const smart = ends === "smart";
	const [pause, setPause] = smart ? longest : fixed;
	const why = failureText(failure);
	const model = modelOf(voices, speaker);
	const languages = languagesOf(offerOf(voices, model));
	const { language } = resolved(voices, speaker, speaking);
	/** Saves `next` and lets the Pi's voice speak like it. */
	const save = (next: Speaking) => {
		void action.overlap((ctx) => set(next, ctx));
		const as = resolved(voices, speaker, next);
		if (as.voice !== "") playSample(as);
	};
	return (
		<Stack data-voice-section="" gap="medium">
			{why === undefined ? null : <ErrorLine text={why} />}
			{voices === null && failure === null ? <Text data-voice-unconfigured="">{t("dlNobody")}</Text> : null}
			<RowList data={{ "data-voice-choices": "" }}>
				{languages.length > 0 && language !== undefined ? (
					<PickRow
						data={{ "data-voice-language": language }}
						label={t("language")}
						onPick={(next) => save({ ...speaking, language: next })}
						options={languages.map((option) => ({ value: option.id, label: option.name }))}
						value={language}
					/>
				) : null}
				{model === "qwen" ? null : (
					<PickRow
						data={{ "data-voice-speed": String(speaking.speed) }}
						label={t("speed")}
						onPick={(next) => save({ ...speaking, speed: Number(next) })}
						options={withOwn(SPEEDS, speaking.speed).map((value) => ({
							value: String(value),
							label: t("times", String(value)),
						}))}
						value={String(speaking.speed)}
					/>
				)}
				{voices?.heard === undefined ? null : (
					<PickRow
						data={{ "data-voice-heard": heardOf(voices, heard) ?? ANY }}
						description={t("heardHint")}
						label={t("heard")}
						onPick={(next) => void action.overlap((ctx) => setHeard(next === ANY ? null : next, ctx))}
						options={[
							{ value: ANY, label: t("heardAny") },
							...voices.heard.map((option) => ({ value: option.id, label: option.name })),
						]}
						value={heardOf(voices, heard) ?? ANY}
					/>
				)}
				<PickRow
					data={{ "data-voice-pause": String(pause) }}
					label={t(smart ? "longest" : "pause")}
					onPick={(next) => void action.overlap((ctx) => setPause(Number(next), ctx))}
					options={withOwn(smart ? LONGEST : PAUSES, pause).map((value) => ({
						value: String(value),
						label: t("seconds", value.toFixed(1)),
					}))}
					value={String(pause)}
				/>
			</RowList>
			<ErrorLine text={action.error} />
		</Stack>
	);
}

/** The numbers offered, with the stored one among them. */
const withOwn = (offered: readonly number[], own: number) => [...new Set([...offered, own])].sort((a, b) => a - b);
