// The Speech service's page. In a place's Settings: which model and voice speak there, nothing else. In Global's:
// which model and voice speak on this Pi (`models.tsx`), and folded below,
// where pi-speech runs: on this machine, or on another one at an address, whether its token is set with a field for a new
// one (masked, saved on Enter or leaving it, cleared once stored: the token goes to the server once and is kept in
// Secrets), and whether it answers, is pi-speech and new enough. Admins of Global change it (Manage); everyone else reads
// it.

import {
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
import { AutosaveRow } from "./autosave-row.tsx";
import { type OwnProgress, type SpeechKind, VoiceService } from "./contract.ts";
import { messages } from "./messages.ts";
import { EndRows, Licences, MODELS_READ, Models, PlaceModels } from "./models.tsx";
import { NoteLink } from "./note-link.tsx";
import { useFailureText } from "./speech-failure.tsx";
import { TroubleText } from "./trouble.tsx";
import styles from "./voice.module.css";

/** An address the service is reached at. */
const ADDRESS = /^https?:\/\/[^\s/]+(\/\S*)?$/;

/** An address as stored: trimmed, no trailing slash. */
const normalizeAddress = (text: string) => text.trim().replace(/\/+$/, "");

/** What the Settings part reads (Read gives it all). */
export const SETTINGS_READ = ["url", "tokenSet", "own", "asked", "ownProgress", "global", "speaker", "ends"] as const;

/** What the part reads of the service: its voices and version, or why it can't be used. */
const SETUP_READ = [...MODELS_READ, "failure"] as const;
const SERVICE_READ = ["voices", "failure", "version"] as const;

/** How to run pi-speech on another machine. */
const ELSEWHERE = "https://github.com/badlogic/pi-roam-voice/blob/main/speech/README.md#on-another-machine";

/** The service's one object. */
const NO_PARAMS = {};

type Props = Pick<ThingSettingsProps<typeof SpeechKind, typeof SETTINGS_READ>, "held" | "readOnly">;

/** The Settings part: what speaks here, for everyone; where it runs, folded. */
export function SpeechSettings({ held, readOnly }: Props) {
	const { t } = useMessages(messages);
	const manage = readOnly ? undefined : held.can.manage;
	const { own, ownProgress } = held.data;
	const action = useAction(manage);
	const failureText = useFailureText();
	const service = useHeld(VoiceService, NO_PARAMS, SETUP_READ);
	const known = service.kind === "ready" ? service.held : undefined;
	const why = failureText(known?.data.failure);
	// Read at a place it comes down to, Global's shows only what speaks there.
	if (!held.data.global || readOnly)
		return (
			<div className={styles.page} data-speech-settings="place">
				{known === undefined ? null : <PlaceModels choose={manage} held={held} service={known} />}
			</div>
		);
	return (
		<div className={styles.page} data-speech-settings="">
			{own ? null : <ErrorLine text={why} />}
			{known === undefined ? null : <Models choose={manage} service={known} />}
			{known?.data.setup.state === "ready" ? <EndRows choose={manage} ends={held.data.ends} /> : null}
			<details className={styles.technical} data-speech-technical="" open={!own && why !== undefined}>
				<summary>{t("technical")}</summary>
				<RowList>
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
					{own ? <Here held={held} /> : <Elsewhere held={held} readOnly={readOnly} />}
					<ErrorLine text={action.error} />
				</RowList>
				<Licences />
			</details>
		</div>
	);
}

/** On this machine: what its server is doing. */
function Here({ held }: Pick<Props, "held">) {
	const { t } = useMessages(messages);
	const { asked, ownProgress } = held.data;
	const state = useOwnState(ownProgress);
	return (
		<>
			<ValueRow
				data={{ "data-speech-own": asked ? ownProgress.phase : "unasked" }}
				label={t("ownState")}
				value={asked ? state : t("ownUnasked")}
			/>
			{!asked || ownProgress.problem === null ? null : (
				<RowNote>
					<TroubleText problem={ownProgress.problem} />
				</RowNote>
			)}
			{ownProgress.phase === "ready" ? <ServerRow /> : null}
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
