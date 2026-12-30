// Why the speech server here couldn't be set up, in a sentence for people, and what the system said folded under
// Details (the microphone's sheet, the Speech service's Settings).

import { useMessages } from "@earendil-works/pi-roam/v1/web";
import { messages } from "./messages.ts";
import styles from "./voice.module.css";

/** What went wrong: the disk is full, the network is gone, a file arrived damaged, or something else. */
export type Trouble = "space" | "connection" | "checksum" | "other";

/** What the server's words `problem` are about (its own, pi-speech's `models.rs`, or the system's in English). */
export function troubleOf(words: string): Trouble {
	// Without what it was doing: a path may hold any word.
	const problem = words.replace(/^(making|downloading) .*?: /, "");
	if (/its checksum is|longer than expected/i.test(problem)) return "checksum";
	if (/no space left|not enough space|disk full|quota exceeded/i.test(problem)) return "space";
	// By number too: Windows says it in its own language (10050 to 10065, 11001 to 11004).
	if (
		/look ?up|resolve|dns|nodename|host|network|connect|fetch failed|ENOTFOUND|EAI_AGAIN|time[d ]*out|tls|certificate|proxy|the server answered|early|os error 1(00[56]\d|100[1-4])\)/i.test(
			problem,
		)
	)
		return "connection";
	return /os error (28|39|112)\)/.test(problem) ? "space" : "other";
}

/** The sentence, and the system's words under Details. */
export function TroubleText({ problem }: { readonly problem: string }) {
	const { t } = useMessages(messages);
	const trouble = troubleOf(problem);
	const words = {
		space: t("troubleSpace"),
		connection: t("troubleConnection"),
		checksum: t("troubleChecksum"),
		other: t("troubleOther"),
	};
	return (
		<div className={styles.trouble} data-voice-trouble={trouble} role="alert">
			{words[trouble]}
			<details>
				<summary>{t("troubleDetails")}</summary>
				<code>{problem}</code>
			</details>
		</div>
	);
}
