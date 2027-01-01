// Voice mode and dictation in a session's composer, beside Send, for whoever may send to the conversation's agent: a
// waveform (voice mode: talking with each other) and a microphone with lines of text (dictation: each utterance is sent the same, nothing is
// read aloud, and the agent answers as ever). They show while the speech server can be used, or
// can be set up on this machine (`voice-setup.tsx`: the first tap asks, then it downloads, then the mode starts by itself).
// A tap turns one on (the microphone's permission, the audio unlocked in that tap). On, both look the same: an orb showing
// what goes on (listening, hearing you; in voice mode the agent working, preparing speech, speaking) that pulses with the
// sound, and the microphone, now its mute switch. A tap on the orb stops the speech while an answer is read, lets blocked
// audio play, else ends the mode. The state and an error are its label and
// title; under the composer only an error shows, while it lasts (`VoiceStatus`).
//
// The engine (`voice/engine.ts`, p2's) is one per conversation shown: leaving the conversation (another session, a
// subagent's tab) suspends its voice mode, coming back starts it again until a tap turns it off; closing the page ends
// it. Each utterance becomes the person's message (AgentConversation's Send, as the composer's), the agent's answers
// are read aloud in the person's voice (their preference), and the prompt asks for spoken answers while it runs
// (`VoiceMode`, on the session's worker).

import { Composer, IconButton, Tooltip } from "@earendil-works/elanor-react";
import { type Context, reportError, type SessionId, type WorkspaceId } from "@earendil-works/pi-roam/v1";
import type { ConversationKey } from "@earendil-works/pi-roam/v1/harness";
import { AgentConversation } from "@earendil-works/pi-roam/v1/sessions";
import {
	type Action,
	type ConversationView,
	type Held,
	useAction,
	useHeld,
	useMessages,
	useSheet,
	useWatch,
} from "@earendil-works/pi-roam/v1/web";
import { usePreference } from "@earendil-works/pi-roam/v1/web/preferences";
import type { ComposerButtonProps } from "@earendil-works/pi-roam/v1/web/transcript";
import {
	type CSSProperties,
	useEffect,
	useLayoutEffect,
	useMemo,
	useReducer,
	useRef,
	useState,
	useSyncExternalStore,
} from "react";
import { endOf, heardOf, resolved } from "./choice.ts";
import {
	HeardPreference,
	LongestPreference,
	PausePreference,
	type Speaker,
	SpeakerAt,
	type Speaking,
	VoiceMode,
	VoiceService,
	type Voices,
} from "./contract.ts";
import { DictateIcon, MicIcon, MicOffIcon, WaveIcon } from "./icons.tsx";
import { KeptVoices } from "./kept.ts";
import { messages } from "./messages.ts";
import { sendLog } from "./page-fetch.ts";
import { useSpeaking } from "./speaking.ts";
import { isNew, moveIn, moveOut, movingNow, START, StartChat } from "./start.ts";
import { microphoneError, type VoiceChat, VoiceEngine, type VoicePhase, type VoicePlace } from "./voice/engine.ts";
import styles from "./voice.module.css";
import { SetupSheet, tapOf, useSetupText } from "./voice-setup.tsx";

/**
 * The engines of the conversations shown in this page, by `session#conversation`, and a count of their changes: what
 * the line under the composer follows.
 */
const live = {
	engines: new Map<string, VoiceEngine>(),
	listeners: new Set<() => void>(),
	version: 0,
	changed(): void {
		live.version++;
		for (const listener of live.listeners) listener();
	},
	subscribe(listener: () => void): () => void {
		live.listeners.add(listener);
		return () => {
			live.listeners.delete(listener);
		};
	},
};

/** What the line reads of the speech service. */
const STATUS_READ = ["setup"] as const;

/**
 * Under the composer: how far voice mode's setup is where it is waited for, and voice mode's error in its conversation,
 * while it lasts; nothing while voice mode works.
 */
export function VoiceStatus({ where }: ComposerButtonProps) {
	useSyncExternalStore(live.subscribe, () => live.version);
	const service = useHeld(VoiceService, NO_PARAMS, STATUS_READ);
	const setup = service.kind === "ready" ? service.held.data.setup : undefined;
	const setupText = useSetupText()(setup);
	const key = keyOf(where.session, where.conversation);
	if (key === undefined) return null;
	const engine = live.engines.get(key);
	const refusal = engine?.running ? undefined : refused.get(key);
	if (engine !== undefined && !engine.running && (refusal !== undefined || (setupText && remembered.has(key)))) {
		const failed = refusal !== undefined || setup?.state === "failed";
		return (
			<span
				className={failed ? styles.failed : styles.going}
				data-voice-line={failed ? "error" : "setup"}
				role={failed ? "alert" : "status"}
			>
				{refusal ?? setupText}
			</span>
		);
	}
	// Only an error, while it lasts (a failure that turned voice mode off stays until the next start); the orb shows
	// the state.
	const error = engine?.error;
	if (engine === undefined || error === undefined || (!engine.running && engine.phase !== "error")) return null;
	return (
		<span aria-live="polite" className={styles.failed} data-voice-line="error" role="alert">
			{error}
		</span>
	);
}

/** Every engine made in this page, by conversation (several composers may show one). */
const all = new Map<string, Set<VoiceEngine>>();

/** Whether another engine of conversation `key` runs: its microphone would hear the same answers. */
function othersRunning(key: string, engine: VoiceEngine): boolean {
	return [...(all.get(key) ?? [])].some((other) => other !== engine && other.running);
}

/** Stops the other engines of conversation `key`: one microphone and one playback per conversation. */
function stopOthers(key: string, engine: VoiceEngine): void {
	for (const other of all.get(key) ?? []) if (other !== engine) other.stop();
}

/** What a composer's engine is kept by: its conversation, or the start page; none in a session that has none yet. */
function keyOf(session: SessionId | undefined, conversation: ConversationKey | undefined): string | undefined {
	if (session === undefined) return START;
	return conversation === undefined ? undefined : `${session}#${conversation}`;
}

/** The composer's voice control: in a session's conversation, and on the start page. */
export function VoiceButton({ where }: ComposerButtonProps) {
	if (keyOf(where.session, where.conversation) === undefined) return null;
	return <VoiceControl conversation={where.conversation} session={where.session} workspace={where.workspace} />;
}

/** What the control reads of the speech service: how far it is set up, and its voices (the engine's choice). */
const SERVICE_READ = ["voices", "setup", "ends"] as const;

/** What speaks in the conversation's place. */
const SPEAKER_READ = ["speaker"] as const;

/** The conversation and the voice mode switch: nothing of their state is shown (the engine follows the view). */
const NO_READ = [] as const;

/** The service's one object. */
const NO_PARAMS = {};

/**
 * The conversations whose voice mode or dictation is on in this page (`session#conversation`): leaving one suspends it (the
 * microphone, the room and the audio let go), coming back starts it again, also after the plugin or the page was loaded
 * anew. Only a tap turning it off forgets it.
 */
const remembered = new KeptVoices();

/** Why voice mode can't start or ended, by conversation: the microphone refused ahead, its models removed. */
const refused = new Map<string, string>();

/** As a page opened anew (tests). */
export function forgetAll(): void {
	remembered.clear();
	refused.clear();
}

/** The setup's sheet. */
const SETUP = "voice-setup";

/**
 * Has voice mode (`speaks`) or dictation start in conversation `key` once it is ready. The browser asks for the microphone now, in the tap,
 * rather than minutes later out of nowhere; a refusal is said at once and takes the wait back.
 */
async function waitFor(key: string, speaks: boolean): Promise<void> {
	remembered.set(key, speaks);
	refused.delete(key);
	live.changed();
	try {
		const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
		for (const track of stream.getTracks()) track.stop();
	} catch (error) {
		remembered.delete(key);
		refused.set(key, microphoneError(error));
		live.changed();
	}
}

function VoiceControl({
	session,
	conversation,
	workspace,
}: {
	/** None on the start page. */
	readonly session: SessionId | undefined;
	readonly conversation: ConversationKey | undefined;
	readonly workspace: WorkspaceId;
}) {
	// What this page remembers of its conversations (a wait for voice mode, a refused microphone) shows here too.
	useSyncExternalStore(live.subscribe, () => live.version);
	const { t } = useMessages(messages);
	const params = useMemo(
		() => (session === undefined || conversation === undefined ? undefined : { session, conversation }),
		[session, conversation],
	);
	const service = useHeld(VoiceService, NO_PARAMS, SERVICE_READ);
	const feedHold = useHeld(AgentConversation, params, NO_READ);
	const modeHold = useHeld(VoiceMode, params, NO_READ);
	const serviceHeld = service.kind === "ready" ? service.held : undefined;
	const feed = feedHold.kind === "ready" ? feedHold.held : undefined;
	const mode = modeHold.kind === "ready" ? modeHold.held.can.send : undefined;
	const setup = serviceHeld?.data.setup;
	const ready = setup?.state === "ready";
	const setupText = useSetupText()(setup);
	const sheet = useSheet();
	const { speaking } = useSpeaking();
	const [pause] = usePreference(PausePreference);
	const [longest] = usePreference(LongestPreference);
	const [heard] = usePreference(HeardPreference);
	const ends = serviceHeld?.data.ends ?? "pause";
	const voices = serviceHeld?.data.voices ?? null;
	const place = useMemo(() => ({ workspace }), [workspace]);
	const speakerHold = useHeld(SpeakerAt, place, SPEAKER_READ);
	const speaker = speakerHold.kind === "ready" ? speakerHold.held.data.speaker : null;
	const key = keyOf(session, conversation) ?? START;
	const engine = useVoiceEngine({
		key,
		session,
		conversation,
		feed,
		serviceHeld,
		voices,
		speaker,
		speaking,
		heard,
		mode,
		ready,
	});

	// What ends an utterance reaches the room (again after each welcome: the engine keeps it).
	useEffect(() => engine.setEnds(endOf(ends, pause, longest)), [engine, ends, pause, longest]);

	// The orb follows the sound frame by frame, outside React.
	const orb = useRef<HTMLSpanElement>(null);
	const on = engine.running;
	useEffect(() => {
		if (!on) return;
		let frame = requestAnimationFrame(function draw() {
			const loud = engine.phase === "hearing" || engine.phase === "speaking" || engine.phase === "listening";
			orb.current?.style.setProperty("--level", (loud ? engine.level : 0).toFixed(3));
			frame = requestAnimationFrame(draw);
		});
		return () => cancelAnimationFrame(frame);
	}, [on, engine]);

	// While the audio is held back (no gesture yet: a voice mode started again on coming back, a locked screen), the
	// next touch anywhere lets it play.
	const blocked = engine.audioBlocked;
	useEffect(() => {
		if (!blocked) return;
		const touched = () => engine.unblock();
		addEventListener("pointerdown", touched, { capture: true });
		return () => removeEventListener("pointerdown", touched, { capture: true });
	}, [blocked, engine]);

	// Its models were removed while it listened: it ends here with a sentence, and starts nowhere by itself.
	const removed = on && setup?.state === "unasked";
	const removedText = t("removedWhileOn");
	useEffect(() => {
		if (!removed) return;
		remembered.clear();
		refused.set(key, removedText);
		engine.stop();
		live.changed();
	}, [removed, removedText, engine, key]);

	// It became ready with the sheet open: voice mode starts, the sheet has nothing more to say.
	const open = sheet.isOpen(SETUP);
	useEffect(() => {
		if (ready && open) sheet.close();
	}, [ready, open, sheet]);

	const wanted = remembered.speaks(key);
	const tapFor = (speaks: boolean) => (on ? "toggle" : tapOf(setup?.state, wanted === speaks));
	if (serviceHeld === undefined || tapFor(true) === "none" || (session !== undefined && feed?.can.send === undefined))
		return null;
	const wait = (speaks: boolean) => {
		if (wanted === undefined) return void waitFor(key, speaks);
		remembered.set(key, speaks);
		live.changed();
	};
	const forget = () => {
		remembered.delete(key);
		live.changed();
	};
	const press = (speaks: boolean) => {
		const tap = tapFor(speaks);
		engine.speaks = speaks;
		if (tap === "toggle") return toggle();
		if (tap === "forget") return forget();
		refused.delete(key);
		if (tap !== "ask") wait(speaks);
		if (tap !== "wait-quietly") sheet.open(SETUP);
	};
	const toggle = () => {
		if (engine.running && engine.audioBlocked) return engine.unblock();
		// While an answer is read, a tap stops only that; another turns voice mode off.
		if (engine.reading) return engine.interrupt();
		if (engine.running) {
			remembered.delete(key);
			engine.stop();
		} else {
			remembered.set(key, engine.speaks);
			refused.delete(key);
			stopOthers(key, engine);
			void engine.start();
		}
	};
	const phase = engine.phase;
	const state = engine.waiting > 0 ? t("waiting", engine.waiting) : t(phaseKey(phase));
	const error = engine.error;
	const title = error === undefined ? state : `${state}: ${error}`;
	/** Dictation's icon or the waveform (voice mode); while it runs, the orb. */
	const button = (speaks: boolean) => {
		// The one that runs, or was tapped last: the setup and an error show on it.
		const chosen = engine.speaks === speaks;
		const active = on && chosen;
		const start = t(speaks ? "voiceOn" : "dictateOn");
		const end = t(speaks ? "voiceOff" : "dictateOff");
		const failed = chosen && error !== undefined;
		const off = (chosen && !on ? setupText : undefined) ?? start;
		const label = !active
			? failed && !on
				? `${t("error")}: ${error}. ${start}`
				: off
			: engine.audioBlocked
				? t("unblock")
				: engine.reading
					? `${title}. ${t("stopSpeaking")}`
					: `${title}. ${end}`;
		const going = chosen && !on && (setup?.state === "downloading" || setup?.state === "starting");
		const dot = chosen && (failed || phase === "error" || (!on && setup?.state === "failed"));
		return (
			<Tooltip.Root>
				<Tooltip.Trigger
					render={
						<IconButton
							aria-label={label}
							aria-pressed={active}
							className={styles.button}
							data-voice-button={active ? "on" : "off"}
							data-voice-kind={speaks ? "voice" : "dictate"}
							density="default"
							hierarchy="tertiary"
							onClick={() => press(speaks)}
						/>
					}
				>
					{active ? (
						<span className={styles.orb} data-phase={phase} ref={orb} />
					) : speaks ? (
						<WaveIcon />
					) : (
						<DictateIcon />
					)}
					{going ? (
						<span
							aria-hidden
							className={styles.ring}
							data-state={setup.state}
							style={{ "--percent": setup.percent } as CSSProperties}
						/>
					) : null}
					{dot ? <span aria-hidden className={styles.dot} /> : null}
				</Tooltip.Trigger>
				<Tooltip.Portal>
					<Tooltip.Positioner side="top">
						<Tooltip.Popup>{active || failed ? title : off}</Tooltip.Popup>
					</Tooltip.Positioner>
				</Tooltip.Portal>
			</Tooltip.Root>
		);
	};
	const muteLabel = t(engine.muted ? "unmute" : "mute");
	/** The microphone while a mode is on: it shows whether it hears, and switches that. */
	const mute = (
		<Tooltip.Root>
			<Tooltip.Trigger
				render={
					<IconButton
						aria-label={muteLabel}
						className={styles.mute}
						data-voice-mute={engine.muted ? "on" : "off"}
						density="default"
						hierarchy="tertiary"
						onClick={() => engine.setMuted(!engine.muted)}
					/>
				}
			>
				{engine.muted ? <MicOffIcon /> : <MicIcon />}
			</Tooltip.Trigger>
			<Tooltip.Portal>
				<Tooltip.Positioner side="top">
					<Tooltip.Popup>{muteLabel}</Tooltip.Popup>
				</Tooltip.Positioner>
			</Tooltip.Portal>
		</Tooltip.Root>
	);
	return (
		<span className={styles.control} data-voice={on ? phase : ready ? "off" : setup?.state}>
			{/* Either mode, once on: its orb, and the microphone beside Send. */}
			{button(on ? engine.speaks : true)}
			{on ? mute : button(false)}
			{open ? <SetupSheet onClose={sheet.close} onWait={() => wait(engine.speaks)} /> : null}
		</span>
	);
}

/** A phase's words: its message's key (each phase has one of its name). */
function phaseKey(phase: VoicePhase): VoicePhase {
	return phase;
}

type EngineInputs = {
	readonly key: string;
	readonly session: SessionId | undefined;
	readonly conversation: ConversationKey | undefined;
	readonly feed: Held<typeof AgentConversation> | undefined;
	readonly serviceHeld: Held<typeof VoiceService, typeof SERVICE_READ> | undefined;
	readonly voices: Voices | null;
	readonly speaker: Speaker | null;
	readonly speaking: Speaking;
	readonly heard: string | null;
	readonly mode: Held<typeof VoiceMode>["can"]["send"];
	/** The speech server can be used. */
	readonly ready: boolean;
};

/**
 * The conversation's engine, redrawing its caller at each of its changes: its room the person's (VoiceService's
 * `roomUrl`), its chat the conversation as the person (Read, Send, Stop), its voice the person's preference against the
 * service's voices, and its switch the worker's `VoiceMode` (set while it runs, again whenever that object is new).
 */
function useVoiceEngine({
	key,
	session,
	conversation,
	feed,
	serviceHeld,
	voices,
	speaker,
	speaking,
	heard,
	mode,
	ready,
}: EngineInputs): VoiceEngine {
	const [, changed] = useReducer((count: number) => count + 1, 0);
	// The conversation's calls (sends, stops, the view's watch) may be out together, a send while one is out included
	// (`overlap`, as the composer's); the room's address is the service's.
	const { overlap: run } = useAction(feed);
	const { overlap: ask } = useAction(serviceHeld);
	const { overlap: switchRun } = useAction(mode);
	// What the engine reads when it acts (after the commit): the latest of each.
	const now = useRef({ feed, serviceHeld, voices, speaker, speaking, heard, run, ask, mode, switchRun });
	useLayoutEffect(() => {
		now.current = { feed, serviceHeld, voices, speaker, speaking, heard, run, ask, mode, switchRun };
	});
	// On the start page its composer takes the first words, after what is written there already.
	const composer = Composer.useActions();
	const { empty } = Composer.useStatus();
	const start = useMemo(
		() =>
			session !== undefined
				? undefined
				: new StartChat((text) => {
						composer.insert(text, { at: "end", space: true });
						composer.submit();
					}),
		[session, composer],
	);
	const place = useMemo<VoicePlace>(
		() => ({
			room: {
				address: async () => {
					const service = now.current.serviceHeld;
					if (service === undefined) throw new Error("the speech service isn't reachable yet");
					const answer = await callValue(now.current.ask, (ctx) =>
						session === undefined || conversation === undefined
							? service.plain.startUrl({}, ctx)
							: service.plain.roomUrl({ session, conversation }, ctx),
					);
					return answer.url;
				},
			},
			chat: () => {
				if (start === undefined) return chatOf(now.current.feed, now.current.run);
				return start.chat && { ...start.chat, run: now.current.run };
			},
			settings: () => {
				const { voices, speaker, speaking, heard } = now.current;
				const known = heardOf(voices, heard);
				return { ...resolved(voices, speaker, speaking), ...(known === undefined ? {} : { heard: known }) };
			},
			onChange: () => {
				changed();
				live.changed();
			},
		}),
		[session, conversation, start],
	);
	const own = useMemo(
		() => new VoiceEngine(place.room, place.chat, place.settings, place.onChange, () => true, sendLog),
		[place],
	);
	// The start page's engine comes over to the session its first words made.
	const [taken, take] = useState<{ readonly engine: VoiceEngine; readonly place: VoicePlace }>();
	const engine = taken?.place === place ? taken.engine : own;
	const moving = session === undefined ? undefined : movingNow();
	const view = useWatch(moving === undefined ? undefined : feed?.can.read?.view) as
		| ConversationView
		| null
		| undefined;
	const comes = moving !== undefined && view != null && isNew(view, moving.text);
	useEffect(() => {
		if (!comes || moving === undefined) return;
		moveIn();
		remembered.set(key, moving.engine.speaks);
		moving.engine.moveTo(place);
		take({ engine: moving.engine, place });
	}, [comes, moving, key, place]);
	// The start page's composer has the first words back: no session was made (its own notice says why).
	useEffect(() => {
		if (start?.text === undefined || empty || !engine.running) return;
		// Something typed meanwhile is no refusal.
		if (!JSON.stringify(composer.getValue()).includes(JSON.stringify(start.text).slice(1, -1))) return;
		start.text = undefined;
		engine.stop();
		remembered.delete(key);
		live.changed();
	}, [start, start?.text, empty, engine, key, composer]);
	useEffect(() => {
		live.engines.set(key, engine);
		const mine = all.get(key) ?? new Set<VoiceEngine>();
		mine.add(engine);
		all.set(key, mine);
		const leave = () => {
			const left = engine.left();
			if (left !== undefined) remembered.leave(key, left);
		};
		addEventListener("pagehide", leave);
		return () => {
			// Leaving the conversation suspends its voice mode; it stays remembered. The start page's goes over to the session
			// it made, or ends.
			leave();
			removeEventListener("pagehide", leave);
			if (start !== undefined) remembered.delete(key);
			if (start?.text !== undefined && engine.running) moveOut(engine, start.text, live.changed);
			else engine.stop();
			if (live.engines.get(key) === engine) live.engines.delete(key);
			mine.delete(engine);
			if (mine.size === 0) all.delete(key);
			live.changed();
		};
	}, [engine, key, start]);
	// Back on a conversation whose voice mode was on, or ready after a wait for it: it starts (blocked audio waits for a
	// touch), once somebody sees the page. Started a turn later: a mount taken back at once (StrictMode's replay) never
	// starts a second microphone.
	useEffect(() => {
		if (!ready) return;
		const start = () => {
			if (document.hidden || !remembered.has(key) || engine.running || engine.phase === "error") return;
			// One microphone per conversation in the page: a second composer of it (another pane) starts none.
			if (othersRunning(key, engine)) return;
			engine.speaks = remembered.speaks(key) ?? true;
			void engine.start(remembered.left(key));
		};
		const starting = setTimeout(start);
		document.addEventListener("visibilitychange", start);
		return () => {
			clearTimeout(starting);
			document.removeEventListener("visibilitychange", start);
		};
	}, [engine, key, ready]);
	// biome-ignore lint/correctness/useExhaustiveDependencies: the engine reads the new feed through `now`.
	useEffect(() => engine.rebind(), [engine, feed]);
	// The person's voice reaches the room.
	// biome-ignore lint/correctness/useExhaustiveDependencies: the engine reads the voice through `now`.
	useEffect(() => engine.voiceChanged(), [engine, voices, speaker, speaking]);
	// biome-ignore lint/correctness/useExhaustiveDependencies: the engine reads the language through `now`.
	useEffect(() => engine.heardChanged(), [engine, voices, heard]);
	// The worker's switch follows the engine: on while it runs (set again for a new object: a worker that started
	// again forgot it), off when it stops; its language, the voice's.
	// Dictation leaves the agent as it is: only voice mode asks for spoken answers.
	// Said already while the start page's engine is on its way here: the first answer is a spoken one too.
	const coming = moving?.engine.speaks === true && (view == null || comes);
	const running = (engine.running && engine.speaks) || coming;
	const language = running ? resolved(voices, speaker, speaking).language : undefined;
	useEffect(() => {
		if (mode === undefined) return;
		if (!running && !wasOn.has(mode)) return;
		if (running) wasOn.add(mode);
		else wasOn.delete(mode);
		void switchRun((ctx) => mode.set({ on: running, ...(language === undefined ? {} : { language }) }, ctx)).then(
			(done) => {
				if (done.kind === "failed") reportError("badlogic.voice: voice mode's switch", done.error);
			},
		);
	}, [mode, running, language, switchRun]);
	return engine;
}

/** The switches this page set on (by their object), so turning off is said only to one that was told on. */
const wasOn = new WeakSet<object>();

/**
 * The conversation as voice mode uses it: its view (Read), sending as the person (Send), stopping the agent (Stop),
 * each call through `run`.
 */
function chatOf(feed: Held<typeof AgentConversation> | undefined, run: Action["overlap"]): VoiceChat | undefined {
	const view = feed?.can.read?.view;
	const send = feed?.can.send?.submit;
	const stop = feed?.can.stop?.abort;
	if (view === undefined || send === undefined) return undefined;
	return {
		// The feed's `view` is Durable's conversation view, sent as `unknown()` (no schema).
		view: view as VoiceChat["view"],
		chatMode: false,
		agentName: "Pi",
		run,
		// What the person says while the agent works reaches it at its next step, as a press of Send does (a message
		// that interrupts stops the run first: `voice/transcripts.ts`).
		send: (text, requestId) => callValue(run, (ctx) => send({ parts: [text], whenBusy: "steer", requestId }, ctx)),
		stop: async () => {
			if (stop !== undefined) await callValue(run, (ctx) => stop(ctx));
			return { restored: [] };
		},
	};
}

/** `call`'s value through `run`; its refusal rejects with its words (the engine reports it, or tries again). */
async function callValue<T>(run: Action["overlap"], call: (ctx: Context) => Promise<T>): Promise<T> {
	const result = await run(call);
	if (result.kind === "failed") throw new Error(result.error);
	return result.value;
}
