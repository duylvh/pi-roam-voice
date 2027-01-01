// Voice mode's names, as data every facet imports:
//
// - the Speech service (`badlogic.voice.speech`): where pi-speech runs, this machine or another one's address and token,
//   one in Pi, seeded in Global so every session reaches it; the token is kept in Secrets and never leaves the server.
//   Admins of Global (the owner) manage it.
// - the speech service tools (`badlogic.voice.tools`): the set a place's agents get the tools over the speech service
//   from. Voice mode itself never depends on it.
// - `VoiceService` (on the server): the service's voices for every person, and a single-use address of a
//   conversation's voice room for a person who may send to its agent.
// - `VoiceMode` (on a session's worker): a person's voice mode in one conversation, which turns the prompt section on
//   (short spoken answers), for whoever may send there.
// - the person's voice (voice, speed, language) and their pause before an utterance is sent: preferences, so
//   each person keeps one choice on every browser and in every conversation.
// - the routes: the voice room's socket, a voice's sample, the page's voice log, and the token drop.

import {
	admin,
	arr,
	bool,
	EpochMs,
	editor,
	type IdOf,
	method,
	nul,
	num,
	obj,
	oneOf,
	opt,
	Server,
	Session,
	SessionId,
	type Static,
	str,
	union,
	viewer,
	WorkspaceId,
	whileFollowed,
} from "@earendil-works/pi-roam/v1";
import { ConversationKey, toolSwitches } from "@earendil-works/pi-roam/v1/harness";
import { messages } from "./messages.ts";
import { voicePlugin } from "./plugin.ts";

/** A speech service's address (`https://voice.example.com`). */
export const SpeechUrl = str({ min: 1, max: 500, pattern: "^https?://[^\\s/]+(/[^\\s]*)?$" });

/** A speech service's bearer token. */
export const SpeechToken = str({ min: 1, max: 4096 });

/** A voice's id (`supertonic-F1`). */
export const VoiceId = str({ min: 1, max: 64, pattern: "^[A-Za-z0-9_-]+$" });

/** A language: the service's ISO 639-1 code ("en", "de"), a BCP 47 tag accepted too ("pt-BR"). */
export const Language = str({ min: 2, max: 20, pattern: "^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8}){0,3}$" });

/** A language somebody speaks, by the speech server's id for it ("vi", "zh-Hans"). */
export const HeardLanguage = str({ min: 2, max: 20, pattern: "^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8}){0,3}$" });

/**
 * Qwen's voices, once it can be used, and their languages: those that come with the speech server, then those made of a
 * recording by somebody who manages this Pi (`made`: these can be deleted).
 */
export const QwenVoices = obj({
	/** `language`: its recording's; "": not known. */
	voices: arr(obj({ id: str(), name: str(), made: bool(), language: str() })),
	languages: arr(obj({ id: str(), name: str() })),
	defaultLanguage: str(),
});
export type QwenVoices = Static<typeof QwenVoices>;

/** The speech server's voices and languages, with its defaults; `qwen`: null while nobody can use them. */
export const Voices = obj({
	voices: arr(obj({ id: str(), name: str() })),
	languages: arr(obj({ id: str(), name: str() })),
	/** The languages it hears with TinyASR, once chosen; none for a server that has only Parakeet. */
	heard: opt(arr(obj({ id: str(), name: str() }))),
	defaultVoice: str(),
	defaultLanguage: str(),
	qwen: union([QwenVoices, nul()]),
});
export type Voices = Static<typeof Voices>;

/** The speech engines by their names in what is stored: Supertonic and Qwen. */
export const Model = oneOf("supertonic", "qwen");
export type Model = Static<typeof Model>;

/** What speaks, for everyone on this Pi: the model, and the voice chosen last for each; "": none was. */
export const Speaker = obj({ model: Model, supertonic: str(), qwen: str() });
export type Speaker = Static<typeof Speaker>;

/** What voice mode downloads: the speech recognizer (Parakeet, always needed) and the speech engines (one at least). */
export const PARTS = ["parakeet", "supertonic", "qwen"] as const;
export type Part = (typeof PARTS)[number];
export const SPEAKERS = ["supertonic", "qwen"] as const;

/** Their sizes in bytes, to say before anything is downloaded. */
export const PART_BYTES: Readonly<Record<Part, number>> = {
	parakeet: 760_555_950,
	supertonic: 401_276_744,
	qwen: 2_017_148_624,
};

/**
 * What ends an utterance: `pause`, a fixed pause (each person's `PausePreference`); `smart`, that who speaks sounds
 * finished, a small model says, and in any case `LongestPreference`. Without that model it is the fixed pause.
 */
export const Ends = oneOf("pause", "smart");
export type Ends = Static<typeof Ends>;

/**
 * How far a part is on the speech server's machine: `none` (no server answers, or an older one), `missing` (not
 * downloaded), `downloading` (`done` of `total` bytes), `checking` (Qwen: tried out), `ready`, `slow` (Qwen: there, but
 * the machine takes `factor` seconds for a second of speech), `unsupported` (Qwen: its processor can't), `failed`
 * (`problem`).
 */
export const PartState = obj({
	state: oneOf("none", "missing", "downloading", "checking", "ready", "slow", "unsupported", "failed"),
	done: num(),
	total: num(),
	factor: num(),
	problem: union([str(), nul()]),
});
export type PartState = Static<typeof PartState>;
export const PartStates = obj({ parakeet: PartState, supertonic: PartState, qwen: PartState });
export type PartStates = Static<typeof PartStates>;

/**
 * Why the speech server can't be used: it doesn't answer (`detail`: why), it refuses the token, it is no pi-speech, it
 * is too old (`detail`: its version), or its models aren't there yet (`detail`: the percent downloaded, "" while none
 * is).
 */
export const ServiceFailure = obj({ kind: oneOf("unreachable", "token", "other", "old", "models"), detail: str() });
export type ServiceFailure = Static<typeof ServiceFailure>;

/**
 * A person's voice: one of the speech server's, the speed, and the language it speaks. `engine`: `ENGINE` or `QWEN`
 * (older versions stored others: the default voice then).
 */
export const VoiceChoice = obj({
	engine: VoiceId,
	voice: VoiceId,
	speed: num({ min: 0.5, max: 2 }),
	language: opt(Language),
});
export type VoiceChoice = Static<typeof VoiceChoice>;

/** The `engine` of the Supertonic voices, Supertonic's, there on every Pi that has voice mode. */
export const ENGINE = "supertonic";

/** The `engine` of the Qwen voices, Qwen3-TTS's, made of recordings, where an admin added them. */
export const QWEN = "qwen";

/**
 * What the speech server that ships with the plugin is doing: `supported` where the plugin has one for this machine;
 * `done` of `total` bytes while its models download; `problem` why it failed (it tries again by itself).
 */
export const OwnProgress = obj({
	supported: bool(),
	phase: oneOf("off", "starting", "downloading", "ready", "failed"),
	done: num(),
	total: num(),
	problem: union([str(), nul()]),
});
export type OwnProgress = Static<typeof OwnProgress>;

/**
 * What stands between a person and voice mode: nothing (`ready`); nobody set this machine up yet (`unasked`: the voices'
 * licence to accept, then the download); it starts, downloads (`percent` of `total` bytes) or failed (`problem`; it tries
 * again by itself); or an address elsewhere is needed, missing or not usable (`elsewhere`).
 */
export const Setup = obj({
	state: oneOf("ready", "unasked", "starting", "downloading", "failed", "elsewhere"),
	percent: num(),
	total: num(),
	problem: union([str(), nul()]),
});
export type Setup = Static<typeof Setup>;

/** Version 1 of `SpeechKind`: an address and a token. */
const SpeechKindV1 = voicePlugin.thing("speech", {
	version: 1,
	// Agents never make one: they disable it at a place only as Admin, people as Editor.
	placeAtLeast: { people: editor, agents: admin },
	state: { url: str(), tokenSet: bool() },
	methods: {
		/** Sets the service's address. */
		setUrl: method(obj({ url: SpeechUrl })),
		/** Replaces the token (kept in Secrets). */
		setToken: method(obj({ token: SpeechToken })),
		/**
		 * A single-use address (5 minutes) that takes the token as a POST's body from a shell on the server's machine
		 * (`curl --data-binary @-`), so the token never passes through a transcript or a tool call.
		 */
		tokenDrop: method(obj({}), obj({ path: str(), expiresAt: EpochMs })),
	},
	ticks: {
		read: { label: messages.message("tickRead"), gives: ["url", "tokenSet"], atLeast: viewer },
		manage: {
			label: messages.message("tickManage"),
			gives: ["read", "setUrl", "setToken", "tokenDrop"],
			atLeast: admin,
		},
	},
	seed: { name: "Speech service", input: {} },
});

/** Version 2: it may run on this machine. */
const SpeechKindV2 = SpeechKindV1.evolve((e) =>
	e
		.addState("own", bool())
		.addState("ownProgress", OwnProgress)
		.addMethod("setOwn", obj({ own: bool() }), nul())
		.changeTick("read", { gives: ["url", "tokenSet", "own", "ownProgress"] })
		.changeTick("manage", { gives: ["read", "setUrl", "setToken", "tokenDrop", "setOwn"] }),
);

/**
 * The speech service: one in Pi, in Global, always pi-speech; where it runs: on this machine (`own`: the plugin's own,
 * the default where it has one for the machine), or on another one at an address, with whether its token is set (the
 * token stays in Secrets). `asked`: somebody chose this machine (`setOwn`); only then it starts and
 * downloads its models: once a person accepted the voices' licence (`VoiceService`'s `setUp`).
 */
const SpeechKindV3 = SpeechKindV2.evolve((e) =>
	e.addState("asked", bool()).changeTick("read", { gives: ["url", "tokenSet", "own", "ownProgress", "asked"] }),
);

/**
 * Version 4: one may also live in another place, with a model and a voice of its own, for that place and what is below it
 * (`global`: false; a game lab's). All share Pi's one server and its downloads: where it runs is Global's alone, and
 * refused on another. `speaker`: what was chosen for it; null: nothing, it speaks as Global's does.
 */
const SpeechKindV4 = SpeechKindV3.evolve(
	(e) =>
		e
			.addState("global", bool())
			.addState("speaker", union([Speaker, nul()]))
			.addMethod("choose", obj({ model: union([Model, nul()]), voice: opt(VoiceId) }), nul())
			.changeTick("read", { gives: ["url", "tokenSet", "own", "ownProgress", "asked", "global", "speaker"] })
			.changeTick("manage", {
				gives: ["read", "setUrl", "setToken", "tokenDrop", "setOwn", "choose"],
			}),
	// One per place, the nearest counts: made with "Override here", as the sets of agents' tools.
	{ make: { atLeast: { people: editor, agents: admin } }, override: true },
);

/** Version 5: what ends an utterance, for the whole Pi (`Ends`); Global's alone, as where it runs. */
export const SpeechKind = SpeechKindV4.evolve((e) =>
	e
		.addState("ends", Ends)
		.addMethod("setEnds", obj({ ends: Ends }), nul())
		.changeTick("read", { gives: ["url", "tokenSet", "own", "ownProgress", "asked", "global", "speaker", "ends"] })
		.changeTick("manage", {
			gives: ["read", "setUrl", "setToken", "tokenDrop", "setOwn", "choose", "setEnds"],
		}),
);

/** The speech service's id. */
export type SpeechId = IdOf<typeof SpeechKind>;

/** The speech service's id as a schema. */
export const SpeechId = str<SpeechId>({ min: 1, max: 100 });

/**
 * The switches of the agents' tools over the speech service, in the order Settings shows them: each the last part of its
 * tool's name (`badlogic__voice__speech__read`).
 */
export const SPEECH_SWITCHES = ["read", "configure", "drop"] as const;

/**
 * The speech service tools: which of the tools over the speech service a place's agents have, a switch per tool, one set
 * in Pi with every tool on. What they may do with the service stays the service's: its Read and Manage.
 */
export const SpeechToolsKind = voicePlugin.thing("tools", toolSwitches(SPEECH_SWITCHES, "Speech service tools"));

/** The address a speech service starts with: none until its admin sets one. */
export const NO_URL = "";

/**
 * The speech service as people use it (on the server): its voices (null while it isn't set up or can't be used:
 * `failure` says why) and its version, how far it is set up (`setup`) and its `parts`, `download` and `remove`, `refresh` asking it again, and `roomUrl`, a single-use address of
 * a conversation's voice room for the calling person, who may send to the conversation's agent.
 */
export const VoiceService = voicePlugin.remote("service", {
	version: 13,
	params: {},
	hostAddress: () => Server(),
	admission: obj({}),
	state: {
		/** Voice mode is offered: the service is set up, and nothing but a passing silence keeps it from being used. */
		configured: bool(),
		voices: union([Voices, nul()]),
		failure: union([ServiceFailure, nul()]),
		version: union([str(), nul()]),
		setup: Setup,
		/** Whether the caller may set it up: Manage on the speech service, an Admin of Global. */
		manage: bool(),
		/** How many bytes this machine's models take on the disk (0: none; 0 too for who may not manage it). */
		stored: num(),
		parts: PartStates,
		/** What speaks in Global; null: nobody chose yet. */
		speaker: union([Speaker, nul()]),
		/** What ends an utterance on this Pi. */
		ends: Ends,
	},
	methods: {
		refresh: method(),
		/**
		 * Has `parts` downloaded, with those there already, in one go (the recognizer comes along). On this machine the first
		 * one sets voice mode up, and Supertonic's accepts its licence for this Pi (kept with who did and when). Again: tries
		 * what failed again. For whoever may manage the speech service.
		 */
		download: method(obj({ parts: arr(oneOf(...PARTS)) })),
		/**
		 * Deletes speech engines. The last one takes the recognizer along, and voice mode here is as before its setup:
		 * refused while it starts or downloads. Voices people made stay. For whoever may manage the speech service.
		 */
		remove: method(obj({ parts: arr(oneOf(...SPEAKERS)) })),
		/** Tries again how fast Qwen is on that machine; uses it although it was too slow. */
		measureQwen: method(),
		acceptQwen: method(),
		/** Deletes a voice made of a recording. For whoever may manage the speech service. */
		removeVoice: method(obj({ voice: VoiceId })),
		roomUrl: method(obj({ session: SessionId, conversation: ConversationKey }), obj({ url: str() })),
		/** The same before there is a session: a room of the caller's own, for the start page. */
		startUrl: method(obj({}), obj({ url: str() })),
	},
});

/** What speaks at a place: as its nearest Speech service says, else as Global's (null: nobody chose yet). */
export const SpeakerAt = voicePlugin.remote("speaker", {
	version: 1,
	params: { workspace: WorkspaceId },
	hostAddress: () => Server(),
	admission: obj({}),
	// Which service is nearest is told only while somebody looks.
	state: { speaker: whileFollowed(union([Speaker, nul()])) },
});

/**
 * A person's voice mode in one conversation (on the session's worker): `on` is the caller's; while anyone's is on, the
 * conversation's prompt asks for short spoken answers, in `language` when it isn't English. Send (whoever may send to
 * the agent) switches it; it lasts while the person's page holds it.
 */
export const VoiceMode = voicePlugin.remote("mode", {
	version: 1,
	params: { session: SessionId, conversation: ConversationKey },
	hostAddress: ({ session }) => Session({ session }),
	admission: obj({}),
	state: { on: bool() },
	methods: { set: method(obj({ on: bool(), language: opt(Language) })) },
	ticks: {
		read: { gives: ["on"] },
		send: { gives: ["on", "set"] },
	},
});

/** How the person hears it, whatever speaks: the language it speaks, and how fast (Supertonic). */
export const Speaking = obj({ speed: num({ min: 0.5, max: 2 }), language: opt(Language) });
export type Speaking = Static<typeof Speaking>;
export const SpeakingPreference = voicePlugin.preference<Speaking | null>("speaking", {
	version: 1,
	schema: union([Speaking, nul()]),
	default: null,
});

/** The person's voice of before one was chosen for the whole Pi: its speed and language still count (`speakingOf`). */
export const VoicePreference = voicePlugin.preference<VoiceChoice | null>("voice", {
	version: 1,
	schema: union([VoiceChoice, nul()]),
	default: null,
});

/** The shortest, longest and default pause (seconds of silence) that ends an utterance. */
export const MIN_PAUSE = 0.5;
export const MAX_PAUSE = 2;
export const DEFAULT_PAUSE = 0.8;

/** The language the person speaks, heard with TinyASR; null: Parakeet, which finds out among its 25. */
export const HeardPreference = voicePlugin.preference<string | null>("heard", {
	version: 1,
	schema: union([HeardLanguage, nul()]),
	default: null,
});

/** The person's pause before what they said is sent. */
export const PausePreference = voicePlugin.preference<number>("pause", {
	version: 1,
	schema: num({ min: MIN_PAUSE, max: MAX_PAUSE }),
	default: DEFAULT_PAUSE,
});

/** With `Ends`' `smart`: the longest a person can pause before what they said is sent, whatever it sounds like. */
export const LongestPreference = voicePlugin.preference<number>("longest", {
	version: 1,
	schema: num({ min: MIN_PAUSE, max: MAX_PAUSE }),
	default: MAX_PAUSE,
});

/** `WS <ROOM_PATH>/<session>/<conversation>`: the person's voice room of a conversation (a single-use address). */
export const ROOM_PATH = voicePlugin.route("room");

/** `WS <START_PATH>`: a voice room of the person's own before there is a session (a single-use address). */
export const START_PATH = voicePlugin.route("start");

/** `GET <SAMPLE_PATH>?voice&speed&language`: a short sample of a voice as audio/wav, for a signed-in person. */
export const SAMPLE_PATH = voicePlugin.route("sample");

/** `POST <VOICE_PATH>` `{ name, text, audio }` (a WAV file in base64): a voice for this Pi of a recording, by who manages it. */
export const VOICE_PATH = voicePlugin.route("voice");

/** `POST <TRANSCRIPT_PATH>` with a WAV file: `{ text }`, what the recording says. */
export const TRANSCRIPT_PATH = voicePlugin.route("transcript");

/** The largest recording (30 s of mono at 24 kHz and 16 bits, as the page sends it) in bytes, in base64 or not. */
export const MAX_RECORDING_BYTES = 4_000_000;

/** `POST <LOG_PATH>` `{ client, events: [{ t, message }] }`: the page's voice diagnostics, into the server's log. */
export const LOG_PATH = voicePlugin.route("log");

/** `POST <TOKEN_PATH>/<nonce>`: the token drop's address (`SpeechKind.tokenDrop`), the token as the body. */
export const TOKEN_PATH = voicePlugin.route("token");

/** What a voice's sample says, by language (English for one without a sentence here). */
export const SAMPLE_TEXT: Readonly<Record<string, string>> = {
	de: "Hallo! So klinge ich, wenn ich dir meine Antworten vorlese.",
	en: "Hi. This is how I sound when I read my answers to you.",
	es: "¡Hola! Así sueno cuando te leo mis respuestas.",
	fr: "Bonjour ! Voilà ma voix quand je te lis mes réponses.",
	it: "Ciao! Ecco la mia voce quando ti leggo le mie risposte.",
	pt: "Olá! É assim que eu soo quando leio as minhas respostas para você.",
	ru: "Привет! Вот так я звучу, когда читаю тебе свои ответы.",
	ja: "こんにちは。答えを読み上げるときは、こんな声です。",
	ko: "안녕하세요. 답변을 읽어 드릴 때 제 목소리는 이렇습니다.",
};

/** The longest text one speech request synthesizes: the page sends a sentence or two at a time. */
export const MAX_SPEAK_TEXT = 2000;
