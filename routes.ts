// Voice mode's HTTP routes on the server:
//
//   GET  <SAMPLE_PATH>?voice&speed&language  a short sample of a voice as audio/wav, for a signed-in person
//                                                   (the Voice section of their settings), kept per voice and text
//   POST <LOG_PATH>  { client, events: [{ t, message }] }  the page's voice diagnostics, one `[badlogic.voice …]`
//                                                   line each in the server's log (a phone's console is out of reach)
//   POST <TRANSCRIPT_PATH>  a WAV file: { text }, what it says (the page fills it in for a voice made of a recording)
//   POST <VOICE_PATH>  { name, text, audio }  a voice for this Pi, of a recording: { voice }; who manages it only
//   POST <TOKEN_PATH>/<nonce>  the token as the body: a token drop (`SpeechKind.tokenDrop`), single use, 5 minutes;
//                                                   public: the nonce is the capability

import {
	type Ctx,
	checkValue,
	contribute,
	type FacetHost,
	num,
	obj,
	type PiRoamPrincipal,
} from "@earendil-works/pi-roam/v1";
import { Http, type HttpRequest, type HttpResponse } from "@earendil-works/pi-roam/v1/server";
import {
	Language,
	LOG_PATH,
	MAX_RECORDING_BYTES,
	SAMPLE_PATH,
	SAMPLE_TEXT,
	SpeechToken,
	TOKEN_PATH,
	TRANSCRIPT_PATH,
	VOICE_PATH,
	VoiceId,
} from "./contract.ts";
import { writeLog } from "./page-log.ts";
import { voicePlugin } from "./plugin.ts";
import {
	makeVoice,
	managedBy,
	ServiceState,
	type SpeechAddress,
	SpeechRefusal,
	storeToken,
	takeDrop,
	transcriptOf,
	usableSpeech,
	withToken,
} from "./speech.ts";
import { MAX_LOG_EVENTS, MAX_LOG_MESSAGE } from "./voice/protocol.ts";

/** The voice and speed of a sample. */
const SampleVoice = obj({ voice: VoiceId, speed: num({ min: 0.5, max: 2 }) });

/** How many samples are kept (a few voices tried in a row play again at once). */
const KEPT_SAMPLES = 24;

/** Serves the routes on `host`. */
export function serveRoutes(host: FacetHost<PiRoamPrincipal>): void {
	contribute(host, voicePlugin.id("routes"), (self) => {
		const kept = new Map<string, Uint8Array>();
		self.contribute(Http, {
			routes: {
				[`GET ${SAMPLE_PATH}`]: { handler: (request, ctx) => sample(request, ctx, kept) },
				[`POST ${LOG_PATH}`]: { handler: (request, ctx) => log(request, ctx) },
				[`POST ${TRANSCRIPT_PATH}`]: { handler: (request, ctx) => transcript(request, ctx) },
				[`POST ${VOICE_PATH}`]: { handler: (request, ctx) => voice(request, ctx) },
				[`POST ${TOKEN_PATH}/:nonce`]: { handler: (request, ctx) => drop(request, ctx), public: true },
			},
		});
	});
}

/** A voice's sample for a signed-in person. */
async function sample(request: HttpRequest, ctx: Ctx, kept: Map<string, Uint8Array>): Promise<HttpResponse> {
	if ((ctx.principal as PiRoamPrincipal | undefined)?.kind !== "person") return { kind: "error", status: 403 };
	const choice = {
		voice: request.query.get("voice") ?? "",
		speed: Number(request.query.get("speed") ?? "1"),
	};
	const language = request.query.get("language") ?? "en";
	if (checkValue(SampleVoice, choice) !== undefined || checkValue(Language, language) !== undefined)
		return { kind: "error", status: 400 };
	const speech = await usableSpeech(ctx);
	if (speech === undefined) return { kind: "error", status: 503, message: "No speech service" };
	const text = SAMPLE_TEXT[language.split("-")[0] ?? "en"] ?? SAMPLE_TEXT.en!;
	const key = JSON.stringify([speech.url, choice.voice, choice.speed, language, text]);
	let audio = kept.get(key);
	if (audio === undefined) {
		const answer = await withToken(speech, ctx, (token) => synthesize(speech, token, choice, language, text));
		if (answer === undefined) return { kind: "error", status: 502 };
		audio = answer;
		kept.set(key, audio);
		for (const old of kept.keys()) {
			if (kept.size <= KEPT_SAMPLES) break;
			kept.delete(old);
		}
	} else {
		// Played again: the most recently played now.
		kept.delete(key);
		kept.set(key, audio);
	}
	const bytes = audio;
	return {
		kind: "bytes",
		mime: "audio/wav",
		size: bytes.byteLength,
		inline: true,
		read: async (offset, length) => bytes.slice(offset, offset + length),
	};
}

/** The service's `POST /speak` of `text`: the WAV's bytes, none when it refuses. */
export async function synthesize(
	speech: Pick<SpeechAddress, "url">,
	token: string,
	choice: { readonly voice: string; readonly speed: number },
	language: string,
	text: string,
): Promise<Uint8Array | undefined> {
	const reply = await fetch(`${speech.url}/speak`, {
		method: "POST",
		headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
		body: JSON.stringify({ text, ...choice, language }),
		signal: AbortSignal.timeout(30_000),
	});
	return reply.ok ? new Uint8Array(await reply.arrayBuffer()) : undefined;
}

/** What a request about a recording is answered when it fails: the speech server's words for what the person can mend. */
function refusal(error: unknown): HttpResponse {
	if (!(error instanceof SpeechRefusal)) throw error;
	return { kind: "json", value: { error: error.message }, status: error.status < 500 ? error.status : 502 };
}

/** What a recording says, for who manages the speech service; it is kept nowhere. */
async function transcript(request: HttpRequest, ctx: Ctx): Promise<HttpResponse> {
	if (!(await mayManage(ctx))) return { kind: "error", status: 403 };
	const speech = await usableSpeech(ctx);
	if (speech === undefined) return { kind: "error", status: 503, message: "No speech service" };
	const chunks: Uint8Array[] = [];
	for await (const chunk of request.body(MAX_RECORDING_BYTES)) chunks.push(chunk);
	try {
		const text = await transcriptOf(speech, Buffer.concat(chunks), ctx);
		return { kind: "json", value: { text }, status: 200 };
	} catch (error) {
		return refusal(error);
	}
}

/** Whether the caller manages the speech service. */
const mayManage = (ctx: Ctx) =>
	managedBy(ctx).then(
		() => true,
		() => false,
	);

/** Makes a voice of a recording, which speaks from then on. */
async function voice(request: HttpRequest, ctx: Ctx): Promise<HttpResponse> {
	if (!(await mayManage(ctx))) return { kind: "error", status: 403 };
	const body = (await request.json(MAX_RECORDING_BYTES)) as { [key in "name" | "text" | "audio"]?: unknown } | null;
	const { name, text, audio } = body ?? {};
	if (typeof name !== "string" || typeof text !== "string" || typeof audio !== "string")
		return { kind: "error", status: 400, message: "Expected { name, text, audio }" };
	const speech = await usableSpeech(ctx);
	if (speech === undefined) return { kind: "error", status: 503, message: "No speech service" };
	try {
		const id = await makeVoice(speech, { name, text, audio }, ctx);
		return { kind: "json", value: { voice: id }, status: 200 };
	} catch (error) {
		return refusal(error);
	}
}

/** The page's voice log: each event a line of the server's log, named by the person and the page's client id. */
async function log(request: HttpRequest, ctx: Ctx): Promise<HttpResponse> {
	const principal = ctx.principal as PiRoamPrincipal | undefined;
	if (principal?.kind !== "person") return { kind: "error", status: 403 };
	const batch = await request.json(MAX_LOG_EVENTS * (4 * MAX_LOG_MESSAGE + 64) + 1024);
	if (!writeLog(principal.person, batch))
		return { kind: "error", status: 400, message: "Expected { client, events: [{ t, message }] }" };
	return { kind: "json", value: null, status: 200 };
}

/** A token drop: the body is the token, put in Secrets for the drop's speech service; the drop is used up. */
async function drop(request: HttpRequest, ctx: Ctx): Promise<HttpResponse> {
	const speech = takeDrop(request.params.nonce ?? "");
	if (speech === undefined) return { kind: "error", status: 404, message: "Unknown or expired token drop" };
	const chunks: Uint8Array[] = [];
	for await (const chunk of request.body(8 * 1024)) chunks.push(chunk);
	const token = Buffer.concat(chunks).toString("utf8").trim();
	for (const chunk of chunks) chunk.fill(0);
	if (checkValue(SpeechToken, token) !== undefined || /\s/.test(token))
		return { kind: "error", status: 400, message: "Expected the token as the body" };
	await storeToken(speech, token, ctx);
	await (await ctx.get(ServiceState, {})).refresh(ctx);
	return { kind: "json", value: { stored: true }, status: 200 };
}
