// The Speech service's Settings part (its thing in Global, Settings → What is here): where pi-speech runs. On this
// machine: a button that starts it the first time, saying what it downloads, then how far that is, whether it runs or
// why it failed. On another machine: how to run it there, its address, whether its token is set with a field for a new
// one (masked, saved on Enter or leaving it, cleared once stored: the token goes to the server once and is kept in
// Secrets), and whether it answers, is pi-speech and new enough. Admins of Global change it (Manage); everyone else
// reads it.

import { Link } from "@earendil-works/elanor-react";
import {
	ActionRow,
	ConfirmSheet,
	ErrorLine,
	PickRow,
	RowList,
	RowNote,
	type ThingSettingsProps,
	useAction,
	useHeld,
	useMessages,
	ValueRow,
} from "@earendil-works/pi-roam/v1/web";
import { useState } from "react";
import { AutosaveRow } from "./autosave-row.tsx";
import { type OwnProgress, type SpeechKind, VoiceService } from "./contract.ts";
import { RECOGNIZER, VOICES_LICENCE } from "./licences.ts";
import { messages } from "./messages.ts";
import { useFailureText } from "./speech-failure.tsx";
import { TroubleText } from "./trouble.tsx";

/** An address the service is reached at. */
const ADDRESS = /^https?:\/\/[^\s/]+(\/\S*)?$/;

/** An address as stored: trimmed, no trailing slash. */
const normalizeAddress = (text: string) => text.trim().replace(/\/+$/, "");

/** What the Settings part reads (Read gives it all). */
export const SETTINGS_READ = ["url", "tokenSet", "own", "asked", "ownProgress"] as const;

/** What the part reads of the service: its voices and version, or why it can't be used. */
const SERVICE_READ = ["voices", "failure", "version"] as const;

/** How to run pi-speech on another machine. */
const ELSEWHERE = "https://github.com/badlogic/pi-roam-voice/blob/main/speech/README.md#on-another-machine";

/** The service, for what it can do. */
const NO_READ = [] as const;

/** The service's one object. */
const NO_PARAMS = {};

type Props = Pick<ThingSettingsProps<typeof SpeechKind, typeof SETTINGS_READ>, "held" | "readOnly">;

/** The Settings part: where it runs, and what that place needs. */
export function SpeechSettings({ held, readOnly }: Props) {
	const { t } = useMessages(messages);
	const manage = readOnly ? undefined : held.can.manage;
	const { own, ownProgress } = held.data;
	const action = useAction(manage);
	return (
		<>
			<RowList data={{ "data-speech-settings": "" }}>
				{ownProgress.supported || own ? (
					<PickRow
						data={{ "data-speech-where": own ? "here" : "elsewhere" }}
						label={t("where")}
						onPick={
							manage && ((next) => void action.overlap((ctx) => manage.setOwn({ own: next === "here" }, ctx)))
						}
						options={[
							{ value: "here", label: t("whereHere") },
							{ value: "elsewhere", label: t("whereElsewhere") },
						]}
						value={own ? "here" : "elsewhere"}
					/>
				) : null}
				{own ? <Here held={held} readOnly={readOnly} /> : <Elsewhere held={held} readOnly={readOnly} />}
				{manage === undefined ? null : <RemoveModels own={own} />}
				<ErrorLine text={action.error} />
			</RowList>
			<RowNote data={{ "data-speech-licences": "" }}>
				{t("licenceTerms")} <NoteLink href={VOICES_LICENCE}>{t("licenceVoices")}</NoteLink>
				{" · "}
				<NoteLink href={RECOGNIZER}>{t("licenceRecognizer")}</NoteLink>
			</RowNote>
		</>
	);
}

/** A link within a note, as small as its text. */
function NoteLink({ href, children }: { readonly href: string; readonly children: string }) {
	return (
		<Link href={href} rel="noopener noreferrer" style={{ fontSize: "inherit" }} target="_blank">
			{children}
		</Link>
	);
}

/** On this machine: the button that starts it the first time, then what it is doing. */
function Here({ held, readOnly }: Props) {
	const { t } = useMessages(messages);
	const manage = readOnly ? undefined : held.can.manage;
	const { asked, ownProgress } = held.data;
	const service = useHeld(VoiceService, NO_PARAMS, NO_READ);
	const voice = service.kind === "ready" ? service.held : undefined;
	const action = useAction(voice);
	const state = useOwnState(ownProgress);
	if (asked)
		return (
			<>
				<ValueRow data={{ "data-speech-own": ownProgress.phase }} label={t("ownState")} value={state} />
				{ownProgress.problem === null ? null : (
					<RowNote>
						<TroubleText problem={ownProgress.problem} />
					</RowNote>
				)}
				{ownProgress.phase === "ready" ? <ServerRow /> : null}
			</>
		);
	return (
		<>
			<ValueRow data={{ "data-speech-own": "unasked" }} label={t("ownState")} value={t("ownUnasked")} />
			<RowNote>{t("setUpHint")}</RowNote>
			{manage === undefined || voice === undefined ? null : (
				<ActionRow
					data={{ "data-speech-set-up": "" }}
					disabled={action.pending}
					label={t("setUp")}
					onChoose={() => void action.overlap((ctx) => voice.plain.setUp(ctx))}
				/>
			)}
			<ErrorLine text={action.error} />
		</>
	);
}

/** What the row reads of the service: what its models take, and whether it is still at work on them. */
const STORED_READ = ["stored", "setup"] as const;

/** The row that takes the downloaded models away, where some are; asked first. */
function RemoveModels({ own }: { readonly own: boolean }) {
	const { t } = useMessages(messages);
	const [asking, setAsking] = useState(false);
	const service = useHeld(VoiceService, NO_PARAMS, STORED_READ);
	if (service.kind !== "ready") return null;
	const { stored, setup } = service.held.data;
	if (stored === 0 && !asking) return null;
	const busy = setup.state === "downloading" || setup.state === "starting";
	const gigabytes = (stored / 1e9).toFixed(1);
	return (
		<>
			<ActionRow
				danger
				data={{ "data-speech-remove": busy ? "busy" : "" }}
				disabled={busy}
				label={t("remove")}
				onChoose={() => setAsking(true)}
			/>
			{busy ? <RowNote>{t("removeBusy")}</RowNote> : null}
			{asking ? (
				<ConfirmSheet
					act={t("removeAct")}
					data={{ "data-speech-remove-sheet": "" }}
					onClose={() => setAsking(false)}
					onConfirm={(ctx) => service.held.plain.removeModels(ctx)}
					text={own ? t("removeText", gigabytes) : t("removeTextElsewhere", gigabytes)}
					title={t("removeTitle")}
				/>
			) : null}
		</>
	);
}

/** What the server here is doing, in a word or two. */
function useOwnState(progress: OwnProgress): string {
	const { t } = useMessages(messages);
	switch (progress.phase) {
		case "downloading": {
			const percent = progress.total === 0 ? 0 : Math.floor((progress.done / progress.total) * 100);
			return t("ownDownloading", percent, (progress.total / 1e9).toFixed(1));
		}
		case "ready":
			return t("ownReady");
		case "failed":
			return t("ownFailed");
		default:
			return t("ownStarting");
	}
}

/** On another machine: how to run it there, its address and token, and what answers. */
function Elsewhere({ held, readOnly }: Props) {
	const { t } = useMessages(messages);
	const manage = readOnly ? undefined : held.can.manage;
	const { url, tokenSet } = held.data;
	return (
		<>
			<RowNote data={{ "data-speech-elsewhere": "" }}>
				{t("elsewhereHint")} <NoteLink href={ELSEWHERE}>{t("elsewhereHow")}</NoteLink>
			</RowNote>
			<AutosaveRow
				check={(text) => (ADDRESS.test(text) ? undefined : t("addressInvalid"))}
				data={{ "data-speech-address": "" }}
				label={t("address")}
				normalize={normalizeAddress}
				of={manage}
				placeholder={t("addressExample")}
				save={manage && ((next, ctx) => manage.setUrl({ url: next }, ctx))}
				value={url}
			/>
			<ValueRow
				data={{ "data-speech-token": String(tokenSet) }}
				description={t("tokenHint")}
				label={t("token")}
				value={tokenSet ? t("tokenSet") : t("tokenUnset")}
			/>
			{manage === undefined ? null : (
				<AutosaveRow
					data={{ "data-speech-new-token": "" }}
					label={tokenSet ? t("replaceToken") : t("newToken")}
					of={manage}
					save={(token, ctx) => manage.setToken({ token }, ctx)}
					secret
					value=""
				/>
			)}
			{url === "" || !tokenSet ? null : <ServerRow />}
			{held.data.ownProgress.supported ? null : (
				<RowNote data={{ "data-speech-no-server": "" }}>{t("noServer")}</RowNote>
			)}
		</>
	);
}

/** The server as it answers: its version and voices, or why it can't be used. */
function ServerRow() {
	const { t } = useMessages(messages);
	const failureText = useFailureText();
	const service = useHeld(VoiceService, NO_PARAMS, SERVICE_READ);
	const data = service.kind === "ready" ? service.held.data : undefined;
	const failure = data?.failure;
	const version = data?.version ?? "";
	const count = data?.voices?.voices.length;
	return (
		<ValueRow
			data={{ "data-speech-server": failure?.kind ?? (count === undefined ? "" : String(count)) }}
			description={failureText(failure)}
			label={t("server")}
			value={
				failure
					? t(failure.kind === "models" ? "serverWaits" : "serverUnusable")
					: count === undefined
						? "…"
						: t("serverAnswers", version, count)
			}
		/>
	);
}
