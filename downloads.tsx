// The one list of what voice mode downloads, for the whole Pi: speech recognition, always needed, and the speech engines.
// A row each: a tick, the size, its licence; one button with what the ticks come to. A row then tells how far it is. A
// sheet at the first tap on the microphone (`voice-setup.tsx`); later the Speech service's page adds and removes single
// ones (`models.tsx`).

import { Button, Checkbox, Link, Meter } from "@earendil-works/elanor-react";
import { ErrorLine, type Held, SheetFrame, useAction, useMessages } from "@earendil-works/pi-roam/v1/web";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { PART_BYTES, PARTS, type Part, type PartState, SPEAKERS, type VoiceService } from "./contract.ts";
import { QWEN_LICENCE, RECOGNIZER, VOICES_LICENCE } from "./licences.ts";
import { messages } from "./messages.ts";
import { isBusy, presentIn, together } from "./parts.ts";
import { troubleOf } from "./trouble.tsx";
import styles from "./voice.module.css";

/** What the list reads of the speech service. */
export const DOWNLOADS_READ = ["setup", "manage", "parts"] as const;

type Service = Held<typeof VoiceService, typeof DOWNLOADS_READ>;

/** The names of the engines, as they are. */
export const NAMES: Readonly<Record<Part, string>> = { parakeet: "Parakeet", supertonic: "Supertonic", qwen: "Qwen" };

/** Where each part's licence is read. */
export const LICENCES: Readonly<Record<Part, string>> = {
	parakeet: RECOGNIZER,
	supertonic: VOICES_LICENCE,
	qwen: QWEN_LICENCE,
};

/** Tenths of a gigabyte, as a row shows them: a total is their sum, so it adds up for who reads it. */
const tenths = (bytes: number) => Math.round(bytes / 1e8);

type Props = {
	readonly service: Service;
	/** Something is being downloaded, as of this tap. */
	readonly onStart?: () => void;
	/** Beside the button, or in its place while it downloads. */
	readonly beside?: ReactNode;
};

export function DownloadList({ service, onStart, beside }: Props) {
	const { t } = useMessages(messages);
	const end = useEnd();
	const { setup, manage, parts } = service.data;
	const action = useAction(service);
	const [ticks, setTicks] = useState<{ readonly [part in Part]?: boolean }>({});
	const present = presentIn(parts);
	// Nothing there yet: all of it, unless somebody says otherwise.
	const nothing = present.length === 0;
	const can = (part: Part) => parts[part].state !== "unsupported";
	const ticked = (part: Part) =>
		can(part) &&
		(present.includes(part) ||
			(part === "parakeet" ? true : (ticks[part] ?? (nothing || parts[part].state === "failed"))));
	const adds = PARTS.filter((part) => ticked(part) && !present.includes(part));
	const going = isBusy(parts) || setup.state === "starting" || setup.state === "downloading";
	const failed = PARTS.some((part) => parts[part].state === "failed") || setup.state === "failed";
	const some = SPEAKERS.some(ticked);
	const total = allTenths(adds) / 10;
	const start = () => {
		onStart?.();
		void action.overlap(async (ctx) => {
			await service.plain.download({ parts: adds }, ctx);
			setTicks({});
		});
	};
	return (
		<div
			className={styles.list}
			data-voice-downloads={going ? "going" : failed ? "failed" : nothing ? "none" : "some"}
		>
			{PARTS.map((part) => {
				const { state, done, total: bytes } = parts[part];
				const name = part === "parakeet" ? t("dlRecognition") : NAMES[part];
				const there = present.includes(part);
				return (
					<div className={styles.item} data-state={state} data-voice-part={part} key={part}>
						{/* biome-ignore lint/a11y/noLabelWithoutControl: the checkbox inside is the kit's. */}
						<label className={styles.itemMain}>
							<Checkbox.Root
								aria-label={name}
								checked={ticked(part)}
								disabled={!manage || going || there || part === "parakeet" || !can(part)}
								onCheckedChange={(on) => setTicks({ ...ticks, [part]: on })}
							>
								<Checkbox.Indicator />
							</Checkbox.Root>
							<span className={styles.itemWords}>
								<span className={styles.itemName}>{name}</span>
								<span className={styles.itemLine}>{t(lineOf(part, parts[part]))}</span>
							</span>
						</label>
						<span className={styles.itemEnd}>
							<span className={styles.itemState} data-voice-part-state={state}>
								{end(part, parts[part])}
							</span>
							<Link className={styles.itemAct} href={LICENCES[part]} rel="noopener noreferrer" target="_blank">
								{t("dlLicence")}
							</Link>
						</span>
						{state === "downloading" || state === "checking" ? (
							<span
								aria-hidden
								className={styles.bar}
								style={{ inlineSize: `${bytes === 0 ? 0 : (done / bytes) * 100}%` }}
							/>
						) : null}
					</div>
				);
			})}
			<ErrorLine text={action.error} />
			{!manage && !going && nothing ? <span className={styles.itemLine}>{t("dlReader")}</span> : null}
			{going ? <Total service={service} /> : null}
			{(manage && !going && adds.length > 0) || beside ? (
				<div className={styles.listActs}>
					{beside}
					{manage && !going && adds.length > 0 ? (
						<Button
							className={styles.touch}
							data-voice-downloads-act=""
							disabled={action.pending || !some}
							hierarchy="primary"
							onClick={start}
						>
							{!some ? t("dlOne") : failed ? t("dlAgain") : t("dlDownload", total.toFixed(1))}
						</Button>
					) : null}
				</div>
			) : null}
			{manage && !going && adds.includes("supertonic") ? (
				<span className={styles.itemLine}>{t("dlAccepts")}</span>
			) : null}
		</div>
	);
}

/** All that is on its way as one: how much of it is here, and about how long the rest takes. */
function Total({ service }: { readonly service: Service }) {
	const { t } = useMessages(messages);
	const { parts } = service.data;
	const wanted = presentIn(parts);
	const { done, total } = together(parts, wanted);
	/** The last half minute's progress, the oldest first. */
	const seen = useRef<{ readonly at: number; readonly done: number }[]>([]);
	useEffect(() => {
		const at = Date.now();
		seen.current = [...seen.current.filter((one) => at - one.at < 30_000 && one.done <= done), { at, done }];
	}, [done]);
	const [oldest] = seen.current;
	const rate = oldest === undefined ? 0 : (done - oldest.done) / Math.max(1, Date.now() - oldest.at);
	const minutes = rate > 0 ? Math.round((total - done) / rate / 60_000) : undefined;
	const gigabytes = (bytes: number) => (bytes / 1e9).toFixed(1);
	return (
		<div className={styles.total} data-voice-total="">
			<Meter.Root aria-label={t("dlTitle")} value={total === 0 ? 0 : (done / total) * 100}>
				<Meter.Track>
					<Meter.Indicator />
				</Meter.Track>
			</Meter.Root>
			<span className={styles.itemLine}>
				{total === 0 ? t("setupStarting") : t("dlProgress", gigabytes(done), (allTenths(wanted) / 10).toFixed(1))}
				{minutes === undefined || done === total ? null : ` · ${t("left", minutes)}`}
			</span>
		</div>
	);
}

const allTenths = (all: readonly Part[]) => all.reduce((sum, part) => sum + tenths(PART_BYTES[part]), 0);

/** Why a download failed, in a few words. */
const TROUBLES = {
	space: "dlNoSpace",
	connection: "dlNoConnection",
	checksum: "dlDamaged",
	other: "dlWrong",
} as const;

/** What stands under a part's name, as its message: what it is for, or what is wrong. */
export function lineOf(part: Part, { state, problem }: PartState) {
	if (state === "failed") return TROUBLES[troubleOf(problem ?? "")];
	if (state === "unsupported") return "dlUnsupported" as const;
	if (state === "slow") return "dlSlow" as const;
	if (state === "checking") return "dlChecking" as const;
	return ({ parakeet: "dlParakeet", supertonic: "dlSupertonic", qwen: "dlQwen" } as const)[part];
}

/** What stands at a part's end: its size, how far it is, that it is there or failed. */
export function useEnd(): (part: Part, now: PartState) => string {
	const { t } = useMessages(messages);
	return (part, { state, done, total }) => {
		if (state === "downloading") return t("dlPercent", total === 0 ? 0 : Math.floor((done / total) * 100));
		if (state === "checking") return t("dlPercent", 100);
		if (state === "ready" || state === "slow") return t("dlReady");
		if (state === "failed") return t("dlFailed");
		return t("dlSize", (tenths(PART_BYTES[part]) / 10).toFixed(1));
	};
}

/** The list as a sheet. */
export function DownloadsSheet({ onClose, ...props }: Props & { readonly onClose: () => void }) {
	const { t } = useMessages(messages);
	return (
		<SheetFrame onClose={onClose} title={t("dlTitle")}>
			<DownloadList {...props} />
		</SheetFrame>
	);
}
