// The microphone while voice mode isn't set up here: what a tap does, and the sheet it opens, the downloads (`downloads.tsx`),
// where voice mode starts by itself once they are there.

import { Button } from "@earendil-works/elanor-react";
import { type Held, useHeld, useMessages } from "@earendil-works/pi-roam/v1/web";
import { type Setup, VoiceService } from "./contract.ts";
import { DOWNLOADS_READ, DownloadsSheet } from "./downloads.tsx";
import { messages } from "./messages.ts";
import styles from "./voice.module.css";

/** The service's one object. */
const NO_PARAMS = {};

/** What a tap on the microphone does, by how far voice mode is set up and whether the tap before asked for it. */
export type Tap =
	/** Turns voice mode on (or off): it is ready. */
	| "toggle"
	/** Shows what setting it up means. */
	| "ask"
	/** Has voice mode start once it is ready, and shows how far it is. */
	| "wait"
	/** As `wait`, without a sheet: ready in a moment. */
	| "wait-quietly"
	/** Takes a quiet wait back. */
	| "forget"
	/** No microphone: it needs an address. */
	| "none";

/** See `Tap`. */
export function tapOf(state: Setup["state"] | undefined, waiting: boolean): Tap {
	switch (state) {
		case "ready":
			return "toggle";
		case "unasked":
		case "failed":
			return "ask";
		case "downloading":
			return "wait";
		case "starting":
			return waiting ? "forget" : "wait-quietly";
		default:
			return "none";
	}
}

/** The words for how far it is, for the microphone and the line under the composer; none while nothing goes on. */
export function useSetupText(): (setup: Setup | undefined) => string | undefined {
	const { t } = useMessages(messages);
	return (setup) => {
		if (setup?.state === "downloading") return t("setupPercent", setup.percent);
		if (setup?.state === "starting") return t("setupStarting");
		if (setup?.state === "failed") return t("setupFailed");
		return undefined;
	};
}

type Props = {
	/** Has voice mode start by itself once it is ready (within the tap: the browser asks for the microphone now). */
	readonly onWait: () => void;
	readonly onClose: () => void;
};

/** The sheet, once the service is held (the microphone holds it already). */
export function SetupSheet(props: Props) {
	const service = useHeld(VoiceService, NO_PARAMS, DOWNLOADS_READ);
	return service.kind === "ready" ? <Sheet {...props} service={service.held} /> : null;
}

function Sheet({
	service,
	onWait,
	onClose,
}: Props & { readonly service: Held<typeof VoiceService, typeof DOWNLOADS_READ> }) {
	const { t } = useMessages(messages);
	const { state } = service.data.setup;
	const going = state === "starting" || state === "downloading";
	return (
		<DownloadsSheet
			beside={
				going ? (
					<Button className={styles.touch} hierarchy="primary" onClick={onClose}>
						{t("setupClose")}
					</Button>
				) : null
			}
			onClose={onClose}
			onStart={onWait}
			service={service}
		/>
	);
}
