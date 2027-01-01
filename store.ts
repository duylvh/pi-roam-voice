// Voice mode's store on the server (`VoiceStore`): one row per speech service (its address and its token's handle in
// Secrets, `""` while none is set), and one saying whether it runs on this machine instead, keyed by the thing's id. There is one (the seeded one in Global); the voice room,
// the samples and the voices read the first row. Server code of this plugin only: it checks no caller (the things
// layer admits them).

import {
	arr,
	bool,
	eq,
	type FacetHost,
	method,
	nul,
	num,
	obj,
	type PiRoamPrincipal,
	queries,
	query,
	str,
	union,
} from "@earendil-works/pi-roam/v1";
import { Ends, Model } from "./contract.ts";
import { voicePlugin } from "./plugin.ts";

/** A speech service as stored: `token` is its secret's handle in Secrets, `""` while none is set. */
const StoredSpeech = obj({ speech: str(), url: str(), token: str() });

/** A speech service as stored (see `StoredSpeech`). */
export type SpeechRow = { readonly speech: string; readonly url: string; readonly token: string };

/** Whether a speech service is the plugin's own server on this machine. */
const StoredOwn = obj({ speech: str(), on: bool() });

/**
 * What was chosen and accepted for a speech service: whether it runs on this machine (`here`), and the voices' licence
 * accepted (`LICENCE`; empty: none yet), who did (a person) and when (ms).
 */
const StoredSetup = obj({ speech: str(), here: bool(), licence: str(), by: str(), at: num() });

/** The voices' licence, by the commit of the files it came with: other files' licence would be asked for anew. */
export const LICENCE = "supertonic-3@3cadd1ee6394adea1bd021217a0e650ede09a323";

/** The parts chosen for a speech service here (`PARTS`), by whom and when (ms). */
const StoredWant = obj({ speech: str(), parts: arr(str()), by: str(), at: num() });

/** What speaks for everyone (`Speaker`), per speech service. */
const StoredSpeaker = obj({ speech: str(), model: Model, supertonic: str(), qwen: str() });

/** What ends an utterance (`Ends`), per speech service. */
const StoredEnds = obj({ speech: str(), ends: Ends });

export const VoiceStore = voicePlugin.local("store", {
	version: 7,
	params: {},
	members: {
		speeches: queries(StoredSpeech, { one: obj({ speech: str() }), all: obj({}) }),
		/** Sets what is given of a service's row (null: kept), making it when it isn't there. */
		setSpeech: method(obj({ speech: str(), url: union([str(), nul()]), token: union([str(), nul()]) })),
		own: queries(StoredOwn, { one: obj({ speech: str() }), all: obj({}) }),
		setups: queries(StoredSetup, { all: obj({}) }),
		/** Chooses where it runs. Here, it starts only once `LICENCE` was accepted (`accept`), now or before. */
		choose: method(obj({ speech: str(), here: bool() })),
		/** What is downloaded here, as chosen; none: from before one could choose, the recognizer and Supertonic. */
		wants: queries(StoredWant, { all: obj({}) }),
		/** Keeps that `by` chose `parts` for a speech service (with Supertonic: accepted `LICENCE`), and has it run here. */
		accept: method(obj({ speech: str(), by: str(), parts: arr(str()) })),
		/** `parts` alone, nothing else changed. */
		want: method(obj({ speech: str(), by: str(), parts: arr(str()) })),
		/** Takes an acceptance back: it runs here no more until somebody accepts again; the place chosen stays. */
		forget: method(obj({ speech: str() })),
		clearSpeech: method(obj({ speech: str() })),
		/** What speaks, for everyone. */
		speakers: queries(StoredSpeaker, { one: obj({ speech: str() }), all: obj({}) }),
		/** Has `model` speak, in `voice`, else in the one it had. */
		speak: method(obj({ speech: str(), model: Model, voice: str() })),
		/** What ends an utterance; no row: a fixed pause. */
		endings: queries(StoredEnds, { all: obj({}) }),
		end: method(StoredEnds),
		/** Has it speak as Global's does again. */
		unspeak: method(obj({ speech: str() })),
	},
});

/** More Speech services than a Pi has: Global's, and one per place that has its own. */
export const MOST = 1000;

/** Global's Speech service alone: the ones of other places have no address, they only choose what speaks. */
const Speeches = voicePlugin.table("speeches", {
	version: 1,
	columns: { speech: str(), url: str(), token: str() },
	key: ["speech"],
});

/** One row per speech service that was ever asked to run on this machine; none: it doesn't. */
const Owns = voicePlugin.table("own", {
	version: 1,
	columns: { speech: str(), on: bool() },
	key: ["speech"],
});

/** One row per speech service whose place was chosen, or whose voices' licence was accepted, since this was asked. */
const Setups = voicePlugin.table("setups", {
	version: 1,
	columns: { speech: str(), here: bool(), licence: str(), by: str(), at: num() },
	key: ["speech"],
});

/** One row per speech service whose downloads were chosen; `parts` with commas between. */
const Wants = voicePlugin.table("wants", {
	version: 1,
	columns: { speech: str(), parts: str(), by: str(), at: num() },
	key: ["speech"],
});

/** One row per speech service whose model or voice was chosen. */
const Speakers = voicePlugin.table("speakers", {
	version: 1,
	columns: { speech: str(), model: str(), supertonic: str(), qwen: str() },
	key: ["speech"],
});

/** What ends an utterance, of Global's Speech service. */
const Endings = voicePlugin.table("endings", {
	version: 1,
	columns: { speech: str(), ends: str() },
	key: ["speech"],
});

/** Serves `VoiceStore` on `host`. */
export function serveStore(host: FacetHost<PiRoamPrincipal>): void {
	host.serve(VoiceStore, (_params, self) => {
		const speeches = self.table(Speeches);
		const owns = self.table(Owns);
		const setups = self.table(Setups);
		const speakers = self.table(Speakers);
		const wants = self.table(Wants);
		const endings = self.table(Endings);
		return {
			speeches: self.queries(
				speeches,
				{ map: ({ speech, url, token }) => ({ speech, url, token }), reads: ["speech", "url", "token"] },
				{
					// The key.
					one: ({ speech }: { speech: string }) => query(Speeches).where((row) => eq(row.speech, speech)),
					all: (_args: Record<string, never>) => query(Speeches),
				},
			),
			own: self.queries(
				owns,
				{ map: ({ speech, on }) => ({ speech, on }), reads: ["speech", "on"] },
				{
					one: ({ speech }: { speech: string }) => query(Owns).where((row) => eq(row.speech, speech)),
					all: (_args: Record<string, never>) => query(Owns),
				},
			),
			setups: self.queries(
				setups,
				{
					map: ({ speech, here, licence, by, at }) => ({ speech, here, licence, by, at }),
					reads: ["speech", "here", "licence", "by", "at"],
				},
				{ all: (_args: Record<string, never>) => query(Setups) },
			),
			wants: self.queries(
				wants,
				{
					map: ({ speech, parts, by, at }) => ({ speech, parts: parts.split(","), by, at }),
					reads: ["speech", "parts", "by", "at"],
				},
				{ all: (_args: Record<string, never>) => query(Wants) },
			),
			speakers: self.queries(
				speakers,
				{
					map: ({ speech, model, supertonic, qwen }) => ({ speech, model: model as Model, supertonic, qwen }),
					reads: ["speech", "model", "supertonic", "qwen"],
				},
				{
					one: ({ speech }: { speech: string }) => query(Speakers).where((row) => eq(row.speech, speech)),
					all: (_args: Record<string, never>) => query(Speakers),
				},
			),
			speak: ({ speech, model, voice }, ctx) =>
				self.tx(async (tx) => {
					const { supertonic, qwen } = (await tx.get(speakers, { speech })) ?? { supertonic: "", qwen: "" };
					const next = { supertonic, qwen, ...(voice === "" ? {} : { [model]: voice }) };
					tx.put(speakers, { speech, model, ...next });
					return null;
				}, ctx),
			endings: self.queries(
				endings,
				{ map: ({ speech, ends }) => ({ speech, ends: ends as Ends }), reads: ["speech", "ends"] },
				{ all: (_args: Record<string, never>) => query(Endings) },
			),
			end: ({ speech, ends }, ctx) =>
				self.tx(async (tx) => {
					tx.put(endings, { speech, ends });
					return null;
				}, ctx),
			unspeak: ({ speech }, ctx) =>
				self.tx(async (tx) => {
					tx.delete(speakers, { speech });
					return null;
				}, ctx),
			choose: ({ speech, here }, ctx) =>
				self.tx(async (tx) => {
					const row = await tx.get(setups, { speech });
					// It ran here before a licence was asked for: that stays so.
					const running = (await tx.get(owns, { speech }))?.on ?? false;
					const chosen = await tx.get(wants, { speech });
					if (row === undefined) tx.put(setups, { speech, here, licence: "", by: "", at: 0 });
					else tx.update(setups, { speech }, { here });
					tx.put(owns, { speech, on: here && (running || row?.licence === LICENCE || chosen !== undefined) });
					return null;
				}, ctx),
			want: ({ speech, by, parts }, ctx) =>
				self.tx(async (tx) => {
					tx.put(wants, { speech, parts: parts.join(","), by, at: Date.now() });
					return null;
				}, ctx),
			accept: ({ speech, by, parts }, ctx) =>
				self.tx(async (tx) => {
					const row = await tx.get(setups, { speech });
					if (row?.licence === LICENCE) tx.update(setups, { speech }, { here: true });
					else if (parts.includes("supertonic"))
						tx.put(setups, { speech, here: true, licence: LICENCE, by, at: Date.now() });
					else tx.put(setups, { speech, here: true, licence: "", by: "", at: 0 });
					tx.put(wants, { speech, parts: parts.join(","), by, at: Date.now() });
					tx.put(owns, { speech, on: true });
					return null;
				}, ctx),
			forget: ({ speech }, ctx) =>
				self.tx(async (tx) => {
					const here = (await tx.get(setups, { speech }))?.here ?? (await tx.get(owns, { speech }))?.on ?? true;
					tx.put(setups, { speech, here, licence: "", by: "", at: 0 });
					tx.put(owns, { speech, on: false });
					tx.delete(wants, { speech });
					return null;
				}, ctx),
			setSpeech: ({ speech, url, token }, ctx) =>
				self.tx(async (tx) => {
					const row = await tx.get(speeches, { speech });
					if (row === undefined) tx.put(speeches, { speech, url: url ?? "", token: token ?? "" });
					else tx.update(speeches, { speech }, { url: url ?? row.url, token: token ?? row.token });
					return null;
				}, ctx),
			clearSpeech: ({ speech }, ctx) =>
				self.tx(async (tx) => {
					tx.delete(speeches, { speech });
					tx.delete(owns, { speech });
					tx.delete(setups, { speech });
					tx.delete(wants, { speech });
					tx.delete(endings, { speech });
					tx.delete(speakers, { speech });
					return null;
				}, ctx),
		};
	});
}
