// Voice mode on a session's worker: each person's switch of a conversation (`VoiceMode`, for whoever may send to the
// session's agent), and the prompt section it turns on. A person's switch lives with their page's hold of it (closing
// the page, losing Send or the linger after it ends it), so a voice mode nobody listens to anymore stops shaping the
// prompt. Kept in memory on purpose: a page that comes back sets it again. And the agents' tools over the Speech service
// (`badlogic__voice__speech`), given through the speech service tools in effect (`SpeechToolsKind`): read it, and for an
// Admin of Global set its address or drop its token from a shell.

import {
	agentKind,
	agentTool,
	bool,
	defineFacet,
	EpochMs,
	obj,
	opt,
	type PiRoamPrincipal,
	str,
	Workspace,
} from "@earendil-works/pi-roam/v1";
import { admitBySessionAccess, chord, defineExtension, section } from "@earendil-works/pi-roam/v1/worker";
import {
	answered,
	defineTool,
	getThingWith,
	HarnessPlugins,
	switchedTools,
	switchesTools,
} from "@earendil-works/pi-roam/v1/worker/harness";
import {
	Ends,
	OwnProgress,
	SPEECH_SWITCHES,
	SpeechId,
	SpeechKind,
	SpeechToolsKind,
	SpeechUrl,
	VoiceMode,
} from "./contract.ts";
import { voicePlugin } from "./plugin.ts";

/** What the section asks of the agent while voice mode is on (English: prompts are never translated). */
export const VOICE_PROMPT = [
	"The person is talking to you by voice: their messages are transcribed speech (expect recognition errors; read them",
	"charitably), and your text replies are read aloud sentence by sentence. Reply in short, plain spoken sentences: no",
	"Markdown, headings, lists, tables, code blocks, URLs or long file paths; say what matters and offer details on",
	"request.",
	"When they pause, what they say may reach you as two or three messages in a row: read those as one.",
	"When you are about to use tools, first say in one short sentence what you are about to do: the person cannot see",
	"your screen, and silence while you work is confusing. A direct answer needs no announcement.",
	"Stay responsive: when the person talks over you, your run is stopped. Hand anything that takes more than a few",
	"seconds (coding, commands, research, multi-step work) to a subagent with your subagent tools, if you have them:",
	"give it a complete brief and do not wait for it, say in one sentence what you handed off, and end your turn. Do",
	"quick lookups yourself. When the subagent reports, tell the person the outcome briefly.",
].join(" ");

/** Whose voice mode is on, per conversation of this worker (by its key): each person's language, if any. */
const voices = new Map<string, Map<string, string | undefined>>();

/** Sets `person`'s voice mode in `conversation`. */
export function setVoice(conversation: string, person: string, on: boolean, language?: string): void {
	const people = voices.get(conversation) ?? new Map<string, string | undefined>();
	if (on) people.set(person, language);
	else people.delete(person);
	if (people.size > 0) voices.set(conversation, people);
	else voices.delete(conversation);
}

/** A language's English name ("German" for "de"), for the prompt; the tag itself where the runtime has none. */
export function languageName(language: string): string {
	try {
		return new Intl.DisplayNames(["en"], { type: "language" }).of(language) ?? language;
	} catch {
		return language;
	}
}

/** The section's text: the spoken style, and the language to answer in when someone chose one other than English. */
export function voicePrompt(language: string | undefined): string {
	if (language === undefined || language.toLowerCase().split("-")[0] === "en") return VOICE_PROMPT;
	const name = languageName(language);
	return `${VOICE_PROMPT} Speak ${name}: reply in ${name}, since your replies are read aloud in ${name}.`;
}

/** The section of `conversation` (Durable's id as text): on while anyone's voice mode is on there. */
export function voiceSection(conversation: string): string | undefined {
	const people = voices.get(conversation);
	if (people === undefined) return undefined;
	// The language of whoever switched on last.
	const languages = [...people.values()];
	return voicePrompt(languages.at(-1));
}

/** The always-installed extension giving every conversation the `voice` section. */
export const voiceExtension = defineExtension({
	name: voicePlugin.id("voice"),
	sections: [section("voice", ({ conversationId }) => voiceSection(String(conversationId)))],
});

/** Where the speech service's id comes from, as the tools' descriptions say it. */
const SPEECH_FROM = `\`speech\` from ${agentTool(Workspace.name, "things")}({ kind: "badlogic__voice__speech" }) (Global's: one of another place only chooses what speaks there, and refuses the rest)`;

/** The tools' namespace: the speech service kind's agent form, with its one line in every request. */
export const SPEECH = {
	name: agentKind(SpeechKind.name),
	description: "Voice mode's speech server: where it runs, and its token set from a shell.",
};

/**
 * The set's own make, config and switch. Pi Roam 1.12 lists them under the set's kind by `description`; later versions
 * put them in `namespace`, the speech service's, and take `makes` too.
 */
const OWN_TOOLS = {
	description: `Speech service tools: which of the tools over voice mode's speech server the agents at and below their place get.`,
	namespace: SPEECH,
	makes: "a speech service",
	names: SPEECH_SWITCHES,
	seed: "Speech service tools",
};

/** badlogic__voice__speech__read: where it runs, the address and whether a token is set. */
function readTool() {
	return defineTool({
		name: agentTool(SpeechKind.name, "read"),
		description: `Reads where voice mode's speech server, pi-speech, runs (${SPEECH_FROM}): on the Pi's machine (\`own\`; \`asked\`: somebody set it up, only then it runs; \`progress\`: what it is doing), or on another one: its address and whether its token is set. And what ends an utterance (\`ends\`): \`pause\`, a fixed pause, or \`smart\`, that it sounds finished. Answers \`{ own, asked, progress, url, tokenSet, ends }\`.`,
		parameters: obj({ speech: SpeechId }),
		structuredOutputSchema: obj({
			own: bool(),
			asked: bool(),
			progress: OwnProgress,
			url: str(),
			tokenSet: bool(),
			ends: Ends,
		}),
		execute: async ({ speech }, _api, context) =>
			answered(
				await chord(async (ctx) => {
					const ref = await getThingWith(SpeechKind, speech, "read", ctx);
					const watched = [
						await ref.own.watch(ctx),
						await ref.asked.watch(ctx),
						await ref.ownProgress.watch(ctx),
						await ref.url.watch(ctx),
						await ref.tokenSet.watch(ctx),
						await ref.ends.watch(ctx),
					] as const;
					const [own, asked, progress, url, tokenSet, ends] = watched;
					const answer = {
						own: own.value,
						asked: asked.value,
						progress: progress.value,
						url: url.value,
						tokenSet: tokenSet.value,
						ends: ends.value,
					};
					await Promise.all(watched.map((one) => one.stop()));
					return answer;
				}, context),
			),
	});
}

/** badlogic__voice__speech__configure: where it runs, and the address. */
function configureTool() {
	return defineTool({
		name: agentTool(SpeechKind.name, "configure"),
		description: `Sets where voice mode's speech server runs (${SPEECH_FROM}): \`own: true\` on the Pi's own machine (it starts, once a person has accepted the voices' licence and the download of 1.1 GB: by tapping the microphone in a session, or in these Settings; you can't accept it for them), \`own: false\` on another one, where someone runs pi-speech, with \`url\` its address, as https://voice.example.com. \`ends\`: what ends an utterance for the whole Pi, \`pause\` (each person's fixed pause) or \`smart\` (that it sounds finished). Needs Manage (Admin of Global). Answers \`{}\`.`,
		parameters: obj({ speech: SpeechId, own: opt(bool()), url: opt(SpeechUrl), ends: opt(Ends) }),
		structuredOutputSchema: obj({}),
		execute: async ({ speech, own, url, ends }, _api, context) =>
			answered(
				await chord(async (ctx) => {
					const ref = await getThingWith(SpeechKind, speech, "manage", ctx);
					if (url !== undefined) await ref.setUrl({ url }, ctx);
					if (own !== undefined) await ref.setOwn({ own }, ctx);
					if (ends !== undefined) await ref.setEnds({ ends }, ctx);
					return {};
				}, context),
			),
	});
}

/** badlogic__voice__speech__drop: a single-use address that takes the token from a shell. */
function dropTool() {
	return defineTool({
		name: agentTool(SpeechKind.name, "drop"),
		description:
			`Makes a single-use address (5 minutes) that takes the speech service's token (${SPEECH_FROM}) as a POST's ` +
			"body, so the token never passes through a tool call or a transcript: pipe it from where it is kept on the " +
			"server's machine, as `sed -n 's/^VOICE_TOKEN=//p' <file> | curl -fsS --data-binary @- <pi's origin><path>` " +
			"(the Pi's own origin, as http://127.0.0.1:<port>). Needs Manage (Admin of Global). Answers `{ path, expiresAt }`.",
		parameters: obj({ speech: SpeechId }),
		structuredOutputSchema: obj({ path: str(), expiresAt: EpochMs }),
		execute: async ({ speech }, _api, context) =>
			answered(
				await chord(
					async (ctx) => (await getThingWith(SpeechKind, speech, "manage", ctx)).tokenDrop({}, ctx),
					context,
				),
			),
	});
}

export default defineFacet((host, self) => {
	self.contribute(HarnessPlugins, [voiceExtension]);
	switchedTools(self, SpeechToolsKind, [readTool(), configureTool(), dropTool()], SPEECH);
	switchesTools(self, SpeechToolsKind, OWN_TOOLS);
	host.serve(
		VoiceMode,
		({ conversation }, principal, _admitted, self) => {
			// One object per person (and grant): their switch, which ends with it.
			const person = principalKey(principal);
			const on = self.writable(false);
			self.open(
				async () => person,
				() => setVoice(conversation, person, false),
			);
			return {
				on: () => self.derive([on], ([value]) => value),
				set: async ({ on: next, language }) => {
					setVoice(conversation, person, next, language);
					on.set(next);
					return null;
				},
			};
		},
		{ admit: admitBySessionAccess(VoiceMode) },
	);
});

/** Who a switch is: the person, or the server and the session's worker (tests, server code). */
function principalKey(principal: PiRoamPrincipal): string {
	switch (principal.kind) {
		case "person":
			return `person:${principal.person}`;
		case "worker":
			return `worker:${principal.session}`;
		default:
			return principal.kind;
	}
}
