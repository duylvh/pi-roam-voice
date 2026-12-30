// The Voice section of the person's own settings (`?modal=pi.chrome.me/voice`): how voice mode sounds and listens to
// them, in every conversation and on every browser (preferences): the voice (a sheet; a
// tap picks one and plays it), the language it speaks, the speed, and the pause before what they said is sent. A pick is saved at once; the speed and the language play the voice again.

import { Stack, Text } from "@earendil-works/elanor-react";
import {
	CheckIcon,
	ChoiceRow,
	ErrorLine,
	PickRow,
	RowList,
	SheetFrame,
	useAction,
	useHeld,
	useMessages,
	useSheet,
	ValueRow,
} from "@earendil-works/pi-roam/v1/web";
import { usePreference } from "@earendil-works/pi-roam/v1/web/preferences";
import { heardOf, languagesOf, PAUSES, resolved, SPEEDS } from "./choice.ts";
import {
	ENGINE,
	HeardPreference,
	PausePreference,
	type VoiceChoice,
	VoicePreference,
	VoiceService,
	type Voices,
} from "./contract.ts";
import { messages } from "./messages.ts";
import { playSample, stopSample } from "./page-fetch.ts";
import { useFailureText } from "./speech-failure.tsx";

/** What the section reads of the speech service. */
const SERVICE_READ = ["configured", "voices", "failure"] as const;

/** The service's one object. */
const NO_PARAMS = {};

/** The pick that is no language: Parakeet finds out. */
const ANY = "any";

/** The voices sheet. */
const VOICES = "badlogic.voice.voices";

/** The Voice section: the speech service's state, then the person's choices. */
export function VoiceSection() {
	const { t } = useMessages(messages);
	const failureText = useFailureText();
	const service = useHeld(VoiceService, NO_PARAMS, SERVICE_READ);
	if (service.kind === "loading") return null;
	if (service.kind !== "ready") return <ErrorLine text={service.kind === "failed" ? service.error : service.why} />;
	const { configured, voices, failure } = service.held.data;
	const why = failureText(failure);
	return (
		<Stack data-voice-section="" gap="medium">
			<Text>{t("sectionHint")}</Text>
			{!configured && failure === null ? <Text data-voice-unconfigured="">{t("notConfigured")}</Text> : null}
			{why === undefined ? null : <ErrorLine text={why} />}
			<Choices voices={voices} />
			<Text>{t("howTo")}</Text>
		</Stack>
	);
}

/** The person's choices against `voices` (null: unknown; the rows show what is stored). */
function Choices({ voices }: { readonly voices: Voices | null }) {
	const { t } = useMessages(messages);
	const sheet = useSheet();
	const [choice, setChoice] = usePreference(VoicePreference);
	const [pause, setPause] = usePreference(PausePreference);
	const [heard, setHeard] = usePreference(HeardPreference);
	const action = useAction();
	const { voice, language, speed } = resolved(voices, choice);
	const languages = languagesOf(voices);
	const voiceName = voices?.voices.find((option) => option.id === voice)?.name;
	/** Saves `next` (the service's default: null) and plays it when asked. */
	const save = (next: VoiceChoice | null, play: boolean) => {
		void action.overlap((ctx) => setChoice(next, ctx));
		if (play) playSample(resolved(voices, next));
	};
	/** The current choice with `change`, as stored. */
	const changed = (change: Partial<VoiceChoice>): VoiceChoice => {
		return { engine: ENGINE, ...resolved(voices, choice), ...change };
	};
	return (
		<>
			<RowList data={{ "data-voice-choices": "" }}>
				<ValueRow
					data={{ "data-voice-voice": voice }}
					label={t("voice")}
					onChoose={voices === null ? undefined : () => sheet.open(VOICES)}
					value={voiceName ?? (choice === null ? t("serviceDefault") : choice.voice)}
				/>
				{languages.length > 0 && language !== undefined ? (
					<PickRow
						data={{ "data-voice-language": language }}
						label={t("language")}
						onPick={(next) => save(changed({ language: next }), true)}
						options={languages.map((option) => ({ value: option.id, label: option.name }))}
						value={language}
					/>
				) : null}
				<PickRow
					data={{ "data-voice-speed": String(speed) }}
					label={t("speed")}
					onPick={voices === null ? undefined : (next) => save(changed({ speed: Number(next) }), true)}
					options={speedOptions(speed).map((value) => ({
						value: String(value),
						label: t("times", String(value)),
					}))}
					value={String(speed)}
				/>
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
					description={t("pauseHint")}
					label={t("pause")}
					onPick={(next) => void action.overlap((ctx) => setPause(Number(next), ctx))}
					options={pauseOptions(pause).map((value) => ({
						value: String(value),
						label: t("seconds", value.toFixed(1)),
					}))}
					value={String(pause)}
				/>
			</RowList>
			<ErrorLine text={action.error} />
			{voices !== null && sheet.isOpen(VOICES) ? (
				<SheetFrame
					onClose={() => {
						stopSample();
						sheet.close();
					}}
					title={t("voice")}
				>
					<Text>{t("tapToHear")}</Text>
					<RowList>
						<ChoiceRow
							current={choice === null}
							data={{ "data-voice-row": "" }}
							end={choice === null ? <CheckIcon /> : null}
							Icon={undefined}
							name={t("serviceDefault")}
							onChoose={() => save(null, true)}
						/>
					</RowList>
					<RowList>
						{voices.voices.map((each) => {
							const chosen = choice !== null && each.id === voice;
							return (
								<ChoiceRow
									current={chosen}
									data={{ "data-voice-row": each.id }}
									end={chosen ? <CheckIcon /> : null}
									Icon={undefined}
									key={each.id}
									name={each.name}
									onChoose={() => save(changed({ voice: each.id }), true)}
								/>
							);
						})}
					</RowList>
				</SheetFrame>
			) : null}
		</>
	);
}

/** The speeds offered, with the stored one among them. */
function speedOptions(speed: number): number[] {
	return [...new Set([...SPEEDS, speed])].sort((a, b) => a - b);
}

/** The pauses offered, with the stored one among them. */
function pauseOptions(pause: number): number[] {
	return [...new Set([...PAUSES, pause])].sort((a, b) => a - b);
}
