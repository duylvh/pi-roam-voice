// The sheet that adds a voice for Qwen: recorded here, by reading a short text aloud, or from a file. Then what is said in
// it, filled in, and a name. The recording goes to the speech server once; it keeps what it needs of it to speak like
// this, and the words, never the recording.

import { Button, Input, TextArea } from "@earendil-works/elanor-react";
import { ErrorLine, SheetFrame, useMessages } from "@earendil-works/pi-roam/v1/web";
import { useEffect, useId, useRef, useState } from "react";
import { type Capture, capture } from "./capture.ts";
import { MicIcon, PlayIcon } from "./icons.tsx";
import { messages } from "./messages.ts";
import { makeVoice, transcribe } from "./page-fetch.ts";
import { READ_ALOUD, saidOf } from "./read-aloud.ts";
import { LONGEST, type Recording, type RecordingTrouble, recordedOf, recordingOf, SHORTEST } from "./recording.ts";
import { microphoneError } from "./voice/engine.ts";
import styles from "./voice.module.css";

/** What is asked for: long enough for a good voice, short enough for a quick start of its answers. */
const AIM = [10, 15] as const;

type Props = {
	/** The language read aloud, at first. */
	readonly language: string;
	readonly languages: readonly { readonly id: string; readonly name: string }[];
	readonly onClose: () => void;
	/** The voice is there, and speaks for everyone. */
	readonly onAdded: (voice: string) => void;
};

/** Where one is: choosing how, reading aloud, waiting for a file or the words, or with a recording to name. */
type Step =
	| { readonly at: "how" }
	| { readonly at: "record"; readonly running: boolean }
	| { readonly at: "reading" }
	| {
			readonly at: "words";
			readonly recording: Recording;
			readonly from: "record" | "file";
			readonly saving: boolean;
	  };

export function AddVoice({ language: first, languages, onClose, onAdded }: Props) {
	const { t } = useMessages(messages);
	const [step, setStep] = useState<Step>({ at: "how" });
	const [language, setLanguage] = useState(first in READ_ALOUD ? first : "en");
	const [name, setName] = useState("");
	const [text, setText] = useState("");
	const [error, setError] = useState<string>();
	const picker = useRef<HTMLInputElement>(null);
	const running = useRef<Capture>(undefined);
	const gone = useRef(false);
	const fields = useId();
	// Closed, it listens no more.
	useEffect(() => {
		gone.current = false;
		return () => {
			gone.current = true;
			running.current?.drop();
		};
	}, []);

	/** With what was recorded or picked: the words of it, then the name. */
	const take = async (recording: Recording | RecordingTrouble, from: "record" | "file") => {
		if (gone.current) return;
		if ("kind" in recording) {
			setStep(from === "record" ? { at: "record", running: false } : { at: "how" });
			setError(
				recording.kind === "short" ? t("addShort", recording.seconds.toFixed(0), SHORTEST) : t("addUnreadable"),
			);
			return;
		}
		const heard = await transcribe(recording.wav).catch(() => "");
		if (gone.current) return;
		setText(from === "record" ? saidOf(READ_ALOUD[language] ?? "", heard) : heard);
		setStep({ at: "words", recording, from, saving: false });
	};

	const record = async () => {
		setError(undefined);
		try {
			const started = await capture();
			if (gone.current) return started.drop();
			running.current = started;
			setStep({ at: "record", running: true });
		} catch (refused) {
			setError(microphoneError(refused));
		}
	};

	const stop = async () => {
		const ended = running.current;
		if (ended === undefined) return;
		running.current = undefined;
		setStep({ at: "reading" });
		const { samples, rate } = await ended.stop();
		await take(await recordedOf(samples, rate), "record");
	};

	const pick = async (file: File | undefined) => {
		if (file === undefined) return;
		setError(undefined);
		setStep({ at: "reading" });
		await take(await recordingOf(file), "file");
	};

	const save = async (now: Extract<Step, { at: "words" }>) => {
		setError(undefined);
		setStep({ ...now, saving: true });
		try {
			onAdded(await makeVoice({ name: name.trim(), text: text.trim(), audio: now.recording.wav }));
			onClose();
		} catch (failed) {
			setStep({ ...now, saving: false });
			setError(t("addFailed", failed instanceof Error ? failed.message : String(failed)));
		}
	};

	const file = (
		<input
			accept="audio/*,video/mp4"
			aria-label={t("addFile")}
			data-voice-add-file=""
			hidden
			onChange={(event) => {
				void pick(event.target.files?.[0]);
				// The same file again is a pick, too.
				event.target.value = "";
			}}
			ref={picker}
			type="file"
		/>
	);
	return (
		<SheetFrame onClose={onClose} title={t("addVoice")}>
			<div
				className={styles.setup}
				data-voice-add-step={step.at === "record" && step.running ? "recording" : step.at}
			>
				{file}
				{step.at === "how" ? (
					<>
						<div className={styles.ways}>
							<button
								className={styles.way}
								data-voice-add-record=""
								onClick={() => {
									setError(undefined);
									setStep({ at: "record", running: false });
								}}
								type="button"
							>
								<MicIcon />
								{t("addRecord")}
							</button>
							<button
								className={styles.way}
								data-voice-add-pick=""
								onClick={() => picker.current?.click()}
								type="button"
							>
								<FileIcon />
								{t("addFile")}
							</button>
						</div>
						<span className={styles.itemLine}>{t("addEveryone")}</span>
					</>
				) : step.at === "record" ? (
					<>
						<div className={styles.readHead}>
							<span className={styles.itemLine}>{t("addRead")}</span>
							<select
								aria-label={t("language")}
								className={styles.pick}
								disabled={step.running}
								onChange={(event) => setLanguage(event.target.value)}
								value={language}
							>
								{languages
									.filter(({ id }) => id in READ_ALOUD)
									.map(({ id, name: called }) => (
										<option key={id} value={id}>
											{called}
										</option>
									))}
							</select>
						</div>
						<p className={styles.read} data-voice-add-read="" lang={language}>
							{READ_ALOUD[language]}
						</p>
						<Recorder capture={step.running ? running.current : undefined} onStart={record} onStop={stop} />
					</>
				) : step.at === "reading" ? (
					<span aria-live="polite" className={styles.itemLine}>
						{t("addReading")}
					</span>
				) : (
					<>
						<Listen
							again={() => {
								setError(undefined);
								if (step.from === "file") picker.current?.click();
								else setStep({ at: "record", running: false });
							}}
							from={step.from}
							recording={step.recording}
						/>
						<label className={styles.field} htmlFor={`${fields}words`}>
							{t("addWords")}
							<TextArea
								data-voice-add-words=""
								disabled={step.saving}
								id={`${fields}words`}
								maxLength={1000}
								onValueChange={setText}
								rows={4}
								value={text}
							/>
						</label>
						<label className={styles.field} htmlFor={`${fields}name`}>
							{t("addName")}
							<Input
								data-voice-add-name=""
								disabled={step.saving}
								id={`${fields}name`}
								maxLength={60}
								onValueChange={setName}
								value={name}
							/>
						</label>
						<Button
							className={styles.wide}
							data-voice-add-save=""
							disabled={step.saving || name.trim() === "" || text.trim() === ""}
							hierarchy="primary"
							onClick={() => void save(step)}
						>
							{step.saving ? t("saving") : t("save")}
						</Button>
					</>
				)}
				<ErrorLine text={error} />
			</div>
		</SheetFrame>
	);
}

/** The round button that starts and stops, the seconds, and how loud it is. */
function Recorder({
	capture: running,
	onStart,
	onStop,
}: {
	readonly capture: Capture | undefined;
	readonly onStart: () => Promise<void>;
	readonly onStop: () => Promise<void>;
}) {
	const { t } = useMessages(messages);
	const [seconds, setSeconds] = useState(0);
	const meter = useRef<HTMLSpanElement>(null);
	const end = useRef(onStop);
	end.current = onStop;
	useEffect(() => {
		if (running === undefined) return;
		let frame = requestAnimationFrame(function draw() {
			meter.current?.style.setProperty("--level", running.level().toFixed(3));
			const now = Math.floor(running.seconds());
			setSeconds(now);
			// Long enough for anything: it ends by itself.
			if (now >= LONGEST) return void end.current();
			frame = requestAnimationFrame(draw);
		});
		return () => cancelAnimationFrame(frame);
	}, [running]);
	const on = running !== undefined;
	return (
		<div className={styles.recorder}>
			<span aria-hidden className={styles.level} data-on={on ? "" : undefined} ref={meter} />
			<button
				aria-label={on ? t("addStop") : t("addStart")}
				className={styles.record}
				data-on={on ? "" : undefined}
				data-voice-add-go=""
				onClick={() => void (on ? onStop() : onStart())}
				type="button"
			/>
			<span className={styles.count} data-enough={seconds >= AIM[0] ? "" : undefined} role="timer">
				{on ? t("seconds", String(seconds)) : t("addAim", AIM[0], AIM[1])}
			</span>
		</div>
	);
}

/** The recording to hear, and to make or pick again. */
function Listen({
	recording,
	from,
	again,
}: {
	readonly recording: Recording;
	readonly from: "record" | "file";
	readonly again: () => void;
}) {
	const { t } = useMessages(messages);
	const [playing, setPlaying] = useState(false);
	const sound = useRef<HTMLAudioElement>(null);
	const [address, setAddress] = useState<string>();
	useEffect(() => {
		const made = URL.createObjectURL(new Blob([recording.wav], { type: "audio/wav" }));
		setAddress(made);
		return () => URL.revokeObjectURL(made);
	}, [recording]);
	return (
		<div className={styles.listen}>
			{/* biome-ignore lint/a11y/useMediaCaption: its words are in the field below. */}
			<audio
				onEnded={() => setPlaying(false)}
				onPause={() => setPlaying(false)}
				onPlay={() => setPlaying(true)}
				ref={sound}
				src={address}
			/>
			<Button
				data-voice-add-listen=""
				hierarchy="secondary"
				onClick={() => {
					if (playing) sound.current?.pause();
					else void sound.current?.play();
				}}
			>
				<PlayIcon playing={playing} />
				{t("seconds", recording.seconds.toFixed(0))}
			</Button>
			<Button data-voice-add-again="" hierarchy="tertiary" onClick={again}>
				{from === "record" ? t("addAgain") : t("addOther")}
			</Button>
		</div>
	);
}

function FileIcon() {
	return (
		<svg
			aria-hidden="true"
			fill="none"
			height="1.25em"
			stroke="currentColor"
			strokeWidth="2"
			viewBox="0 0 24 24"
			width="1.25em"
		>
			<path d="M6 3h8l4 4v14H6zM14 3v4h4" strokeLinejoin="round" />
		</svg>
	);
}
