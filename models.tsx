// What speaks: the model, and the voice of that model. The main part of the Speech service's page, in Global's Settings
// (`Models`) for everyone, and in those of a place that has a Speech service of its own (`PlaceModels`), where only what
// is there can be chosen, or that it speaks as Global's does. In Global's: A model that isn't there has its size and Download in its row, and its progress; one that is there
// is chosen by a tap. Below, the chosen model's voices, each to hear and to choose; Qwen's are made of recordings.

import { Button, IconButton, Link, Radio } from "@earendil-works/elanor-react";
import {
	AddIcon,
	ConfirmSheet,
	DeleteIcon,
	ErrorLine,
	type Held,
	PickRow,
	RowList,
	type ThingSettingsProps,
	useAction,
	useMessages,
	useSheet,
} from "@earendil-works/pi-roam/v1/web";
import { useEffect, useState } from "react";
import { AddVoice } from "./add-voice.tsx";
import { adopted, inLanguage, languageOf, languagesOf, modelOf, offerOf, resolved, voiceOf } from "./choice.ts";
import {
	type Ends,
	type Model,
	PARTS,
	type Part,
	SPEAKERS,
	type Speaker,
	type SpeechKind,
	type VoiceService,
} from "./contract.ts";
import { DownloadList, LICENCES, lineOf, NAMES, useEnd } from "./downloads.tsx";
import { PlayIcon } from "./icons.tsx";
import { ENDS_MODEL } from "./licences.ts";
import { messages } from "./messages.ts";
import { playSample, stopSample, useSample } from "./page-fetch.ts";
import { isBusy, presentIn } from "./parts.ts";
import { useSpeaking } from "./speaking.ts";
import styles from "./voice.module.css";

/** What the page reads of the speech service. */
export const MODELS_READ = ["setup", "manage", "parts", "voices", "speaker"] as const;

type Service = Held<typeof VoiceService, typeof MODELS_READ>;

/** The sheet that adds a voice. */
const ADD = "badlogic.voice.add";

/** The thing of a Speech service, as its page holds it. */
type SpeechHeld = Pick<ThingSettingsProps<typeof SpeechKind, readonly ["global", "speaker"]>["held"], "can" | "data">;

/** Chooses what speaks for a Speech service; nothing for who may not. */
type Choose = SpeechHeld["can"]["manage"];

/** The voice a model first speaks in, chosen by a reader of `language`: one of their language, else the first. */
function firstVoice(part: Part, service: Service, speaker: Speaker | null, language: string) {
	if (part !== "qwen" || speaker?.qwen) return {};
	const own = service.data.voices?.qwen?.voices.find((each) => each.language === language);
	return own === undefined ? {} : { voice: own.id };
}

/** What speaks at one place: as Global's, or a model that is there and a voice of it; Global's own, only to read there. */
export function PlaceModels({
	service,
	held,
	choose,
}: {
	readonly service: Service;
	readonly held: SpeechHeld;
	readonly choose: Choose;
}) {
	const { t, locale } = useMessages(messages);
	const mine = (locale ?? navigator.language).slice(0, 2);
	const { voices, parts, setup } = service.data;
	const { speaker, global } = held.data;
	const action = useAction(choose);
	const { speaking } = useSpeaking();
	const here = SPEAKERS.filter((part) => offerOf(voices, part) !== undefined);
	if (setup.state !== "ready" || voices === null) return <p className={styles.itemLine}>{t("placeUnset")}</p>;
	const model = speaker === null && !global ? undefined : modelOf(voices, speaker);
	const pick = (choice: Parameters<NonNullable<Choose>["choose"]>[0]) =>
		void action.overlap(async (ctx) => choose?.choose(choice, ctx));
	return (
		<div className={styles.list} data-voice-models="place">
			<h3 className={styles.group}>{t("model")}</h3>
			{[...(global ? [] : [undefined]), ...here].map((part) => {
				const name = part === undefined ? t("asGlobal") : NAMES[part];
				return (
					<div className={styles.item} data-voice-model={part ?? "global"} key={part ?? ""}>
						{/* biome-ignore lint/a11y/noLabelWithoutControl: the radio inside is the kit's. */}
						<label className={styles.itemMain}>
							<Choice
								chosen={model === part}
								disabled={choose === undefined}
								label={name}
								name="model"
								onChoose={() =>
									pick(
										part === undefined
											? { model: null }
											: { model: part, ...firstVoice(part, service, speaker, mine) },
									)
								}
							/>
							<span className={styles.itemWords}>
								<span className={styles.itemName}>{name}</span>
								{part === undefined ? null : (
									<span className={styles.itemLine}>{t(lineOf(part, parts[part]))}</span>
								)}
							</span>
						</label>
					</div>
				);
			})}
			<ErrorLine text={action.error} />
			{model === undefined ? null : (
				<VoiceRows
					choose={choose}
					key={model}
					model={model}
					place
					service={service}
					speaker={speaker}
					speaking={speaking}
				/>
			)}
		</div>
	);
}

/** What ends an utterance, for the whole Pi. */
export function EndRows({ ends, choose }: { readonly ends: Ends; readonly choose: Choose }) {
	const { t } = useMessages(messages);
	const action = useAction(choose);
	const all = [
		{ id: "pause", name: t("endsPause"), line: t("endsPauseLine") },
		{ id: "smart", name: t("endsSmart"), line: t("endsSmartLine") },
	] as const;
	return (
		<div className={styles.list} data-voice-ends={ends}>
			<h3 className={styles.group}>{t("ends")}</h3>
			{all.map(({ id, name, line }) => (
				<div className={styles.item} data-voice-end={id} key={id}>
					{/* biome-ignore lint/a11y/noLabelWithoutControl: the radio inside is the kit's. */}
					<label className={styles.itemMain}>
						<Choice
							chosen={ends === id}
							disabled={choose === undefined}
							label={name}
							name="ends"
							onChoose={() => void action.overlap(async (ctx) => choose?.setEnds({ ends: id }, ctx))}
						/>
						<span className={styles.itemWords}>
							<span className={styles.itemName}>{name}</span>
							<span className={styles.itemLine}>{line}</span>
						</span>
					</label>
				</div>
			))}
			<ErrorLine text={action.error} />
		</div>
	);
}

/** What speaks in Global, and so wherever nothing nearer says otherwise. */
export function Models({ service, choose }: { readonly service: Service; readonly choose: Choose }) {
	const { t, locale } = useMessages(messages);
	const mine = (locale ?? navigator.language).slice(0, 2);
	const { voices, speaker, manage, parts, setup } = service.data;
	const action = useAction(choose);
	const { speaking, old } = useSpeaking();
	const speaks = modelOf(voices, speaker);
	/** The model whose voices are shown: the one chosen, though it may have no voice yet. */
	const model: Model = speaker?.model ?? speaks;
	const present = presentIn(parts);
	const going = isBusy(parts) || setup.state === "starting" || setup.state === "downloading";
	const usable = setup.state === "ready" && voices !== null;
	// What the Pi's manager heard before one voice counted for all: theirs is the first.
	const first = manage ? adopted(voices, speaker, old) : undefined;
	const adopt = first === undefined ? "" : `${first.model} ${first.voice}`;
	const { overlap } = action;
	useEffect(() => {
		const [of, voice] = adopt.split(" ");
		if (voice !== undefined && choose !== undefined)
			void overlap((ctx) => choose.choose({ model: of as Model, voice }, ctx));
	}, [adopt, overlap, choose]);
	// Nothing speaks yet: what to download, all at once, as at the first tap on the microphone.
	if (!usable) return parts.parakeet.state === "none" ? null : <DownloadList service={service} />;
	return (
		<div className={styles.list} data-voice-models="">
			<h3 className={styles.group}>{t("model")}</h3>
			{SPEAKERS.map((part) => (
				<ModelRow
					chosen={model === part}
					going={going}
					key={part}
					onChoose={() => {
						const choice = { model: part, ...firstVoice(part, service, speaker, mine) };
						void action.overlap(async (ctx) => choose?.choose(choice, ctx));
					}}
					part={part}
					service={service}
				/>
			))}
			<ModelRow chosen={false} going={going} part="parakeet" service={service} />
			<ErrorLine text={action.error} />
			{present.includes(model) ? (
				<VoiceRows
					choose={choose}
					key={model}
					model={model}
					service={service}
					speaker={speaker}
					speaking={speaking}
				/>
			) : null}
		</div>
	);
}

/** A model: chosen by a tap once it is there, downloaded and removed at its end. */
function ModelRow({
	part,
	service,
	chosen,
	going,
	onChoose,
}: {
	readonly part: Part;
	readonly service: Service;
	readonly chosen: boolean;
	readonly going: boolean;
	readonly onChoose?: () => void;
}) {
	const { t } = useMessages(messages);
	const end = useEnd();
	const { parts, manage } = service.data;
	const action = useAction(service);
	const [removing, setRemoving] = useState(false);
	const { state, done, total } = parts[part];
	const there = state === "ready" || state === "slow";
	const present = presentIn(parts);
	const others = SPEAKERS.some((each) => each !== part && present.includes(each));
	const name = part === "parakeet" ? t("dlRecognition") : NAMES[part];
	const download = () => void action.overlap((ctx) => service.plain.download({ parts: [part] }, ctx));
	const words = (
		<span className={styles.itemWords}>
			<span className={styles.itemName}>{name}</span>
			<span className={styles.itemLine}>{t(lineOf(part, parts[part]))}</span>
		</span>
	);
	return (
		<div className={styles.item} data-state={state} data-voice-model={part}>
			{onChoose === undefined ? (
				<span className={styles.itemMain} data-plain="">
					{words}
				</span>
			) : (
				// biome-ignore lint/a11y/noLabelWithoutControl: the radio inside is the kit's.
				<label className={styles.itemMain}>
					<Choice
						chosen={chosen}
						disabled={!manage || state !== "ready"}
						label={name}
						name="model"
						onChoose={onChoose}
					/>
					{words}
				</label>
			)}
			{state === "missing" || state === "failed" ? (
				<span className={styles.itemEnd} data-row="">
					<span className={styles.itemState}>{end(part, parts[part])}</span>
					{part !== "parakeet" && manage ? (
						<Button
							data-voice-download={part}
							density="compact"
							disabled={going || action.pending}
							hierarchy="secondary"
							onClick={download}
						>
							{state === "failed" ? t("dlAgain") : t("dlGet")}
						</Button>
					) : null}
				</span>
			) : (
				<span className={styles.itemEnd}>
					<span className={styles.itemState} data-voice-part-state={state}>
						{end(part, parts[part])}
					</span>
					{there && part !== "parakeet" && manage && !going ? (
						<button
							className={styles.itemAct}
							data-voice-part-remove={part}
							onClick={() => setRemoving(true)}
							type="button"
						>
							{t("dlRemove")}
						</button>
					) : null}
				</span>
			)}
			{state === "slow" && manage ? (
				<span className={styles.itemActs}>
					<Button
						data-voice-qwen-accept=""
						density="compact"
						hierarchy="secondary"
						onClick={() => void action.overlap((ctx) => service.plain.acceptQwen(ctx))}
					>
						{t("dlAccept")}
					</Button>
					<Button
						density="compact"
						hierarchy="secondary"
						onClick={() => void action.overlap((ctx) => service.plain.measureQwen(ctx))}
					>
						{t("dlMeasure")}
					</Button>
				</span>
			) : null}
			{state === "downloading" || state === "checking" ? (
				<span
					aria-hidden
					className={styles.bar}
					style={{ inlineSize: `${total === 0 ? 0 : (done / total) * 100}%` }}
				/>
			) : null}
			{action.error === undefined ? null : <ErrorLine text={action.error} />}
			{removing && part !== "parakeet" ? (
				<ConfirmSheet
					act={t("dlRemove")}
					data={{ "data-voice-remove-sheet": part }}
					onClose={() => setRemoving(false)}
					onConfirm={(ctx) => service.plain.remove({ parts: [part] }, ctx)}
					text={others ? t(part === "qwen" ? "dlGoesQwen" : "dlGoesSupertonic") : t("dlGoesAll")}
					title={t("dlRemoveTitle", name)}
				/>
			) : null}
		</div>
	);
}

/** One of several, as the kit's radio. */
function Choice({
	chosen,
	disabled,
	label,
	name,
	onChoose,
}: {
	readonly chosen: boolean;
	readonly disabled: boolean;
	readonly label: string;
	readonly name: string;
	readonly onChoose: () => void;
}) {
	return (
		<Radio.Group
			disabled={disabled}
			name={name}
			onValueChange={() => {
				if (!chosen) onChoose();
			}}
			value={chosen ? label : ""}
		>
			<Radio.Root aria-label={label} value={label}>
				<Radio.Indicator />
			</Radio.Root>
		</Radio.Group>
	);
}

/** The voices of `model`: a tap chooses one and lets it speak, the button only lets it speak. In Global also made and deleted. */
function VoiceRows({
	model,
	service,
	speaker,
	speaking,
	choose: chooser,
	place = false,
}: {
	readonly model: Model;
	readonly service: Service;
	readonly speaker: Speaker | null;
	readonly choose: Choose;
	readonly place?: boolean;
	readonly speaking: ReturnType<typeof useSpeaking>["speaking"];
}) {
	const { t, locale } = useMessages(messages);
	const { voices } = service.data;
	const manage = service.data.manage && !place;
	const sheet = useSheet();
	const action = useAction(chooser);
	const [deleting, setDeleting] = useState<{ readonly id: string; readonly name: string }>();
	const playing = useSample();
	const offer = offerOf(voices, model);
	const chosen = voiceOf(voices, speaker, model);
	/** The languages there are recordings in: one is shown at a time, that of the voice chosen at first. */
	const recorded = languagesOf(offer).filter(({ id }) => inLanguage(offer, id).length > 0);
	const mine = (locale ?? navigator.language).slice(0, 2);
	const [shown = [languageOf(offer, chosen), mine, "en"].find((id) => recorded.some((each) => each.id === id)), show] =
		useState<string>();
	const one = recorded.length > 1 && shown !== undefined;
	// Those somebody added come first.
	const all = one ? [...inLanguage(offer, ""), ...inLanguage(offer, shown)] : (offer?.voices ?? []);
	// A sample ends with the page.
	useEffect(() => stopSample, []);
	const play = (voice: string) => {
		// A recording speaks its own language best.
		const own = languageOf(offer, voice);
		const as = resolved(
			voices,
			{ model, supertonic: "", qwen: "", [model]: voice },
			own ? { ...speaking, language: own } : speaking,
		);
		playSample({ ...as, voice });
	};
	const choose = (voice: string) => void action.overlap(async (ctx) => chooser?.choose({ model, voice }, ctx));
	return (
		<>
			<h3 className={styles.group}>{t("voice")}</h3>
			{one ? (
				<RowList>
					<PickRow
						data={{ "data-voice-shown": shown }}
						label={t("language")}
						onPick={show}
						options={recorded.map(({ id, name }) => ({ value: id, label: name }))}
						value={shown}
					/>
				</RowList>
			) : null}
			{all.map((each) => (
				<div className={styles.item} data-voice-row={each.id} key={each.id}>
					{/* biome-ignore lint/a11y/noLabelWithoutControl: the radio inside is the kit's. */}
					<label className={styles.itemMain}>
						<Choice
							chosen={chosen === each.id}
							disabled={chooser === undefined}
							label={each.name}
							name="voice"
							onChoose={() => {
								choose(each.id);
								play(each.id);
							}}
						/>
						<span className={styles.itemName}>{each.name}</span>
					</label>
					{"made" in each && each.made && manage ? (
						<IconButton
							aria-label={t("deleteVoice", each.name)}
							data-voice-delete={each.id}
							hierarchy="tertiary"
							onClick={() => setDeleting(each)}
						>
							<DeleteIcon />
						</IconButton>
					) : null}
					<IconButton
						aria-label={playing === each.id ? t("stopSpeaking") : t("play", each.name)}
						data-voice-play={each.id}
						hierarchy="tertiary"
						onClick={() => (playing === each.id ? stopSample() : play(each.id))}
					>
						<PlayIcon playing={playing === each.id} />
					</IconButton>
				</div>
			))}
			{model === "qwen" && manage ? (
				<button className={styles.add} data-voice-add="" onClick={() => sheet.open(ADD)} type="button">
					<AddIcon />
					{t("addVoice")}
				</button>
			) : null}
			<ErrorLine text={action.error} />
			{sheet.isOpen(ADD) ? (
				<AddVoice
					language={speaking.language ?? offer?.defaultLanguage ?? "en"}
					languages={languagesOf(offer)}
					onAdded={play}
					onClose={sheet.close}
				/>
			) : null}
			{deleting === undefined ? null : (
				<ConfirmSheet
					act={t("deleteAct")}
					data={{ "data-voice-delete-sheet": "" }}
					onClose={() => setDeleting(undefined)}
					onConfirm={(ctx) => service.plain.removeVoice({ voice: deleting.id }, ctx)}
					text={t("deleteVoiceText")}
					title={`${t("deleteVoice", deleting.name)}?`}
				/>
			)}
		</>
	);
}

/** The licences of all of it, small. */
export function Licences() {
	return (
		<span className={styles.itemLine}>
			{PARTS.map((part, n) => (
				<span key={part}>
					{n === 0 ? "" : " · "}
					<Link href={LICENCES[part]} rel="noopener noreferrer" style={{ fontSize: "inherit" }} target="_blank">
						{NAMES[part]}
					</Link>
				</span>
			))}
			{" · "}
			<Link href={ENDS_MODEL} rel="noopener noreferrer" style={{ fontSize: "inherit" }} target="_blank">
				DuplexTurn
			</Link>
		</span>
	);
}
