// A stand-in of pi-speech for the end-to-end test: `GET /health` (without the token), `GET /models`, `GET /voices`, `POST /speak` (a WAV of a few
// samples) and `WS /room`, each refusing a request without the expected bearer token. The room records what each
// connection was told (its headers and its text commands, and how many audio bytes it got), greets it with `welcome`,
// answers `speak` with `tts_start`, one audio frame and `tts_done`, and a microphone frame with `final`.

import { once } from "node:events";
import { createServer, type IncomingMessage } from "node:http";
import type { AddressInfo } from "node:net";
import { WebSocketServer } from "ws";

/** What the room was told by one connection. */
export type RoomConnection = {
	/** Nothing will be said in it (dictation). */
	readonly quiet: boolean;
	readonly headers: Record<string, string | undefined>;
	readonly commands: { type?: string; [key: string]: unknown }[];
	audioBytes: number;
};

/** The voices the stand-in lists. */
export const FAKE_VOICES = {
	engines: [
		{
			id: "supertonic",
			name: "Supertonic 3",
			streaming: false,
			sampleRate: 44100,
			voices: [
				{ id: "supertonic-F1", name: "F1" },
				{ id: "supertonic-M1", name: "M1" },
			],
			languages: [
				{ id: "en", name: "English" },
				{ id: "de", name: "Deutsch" },
			],
			defaultLanguage: "en",
		},
		// Listed by every server that knows them; `state` as the stand-in's `qwen`.
		{
			id: "qwen",
			name: "Qwen3-TTS",
			streaming: true,
			sampleRate: 24000,
			voices: [] as { id: string; name: string; made: boolean; language: string }[],
			languages: [
				{ id: "en", name: "English" },
				{ id: "de", name: "Deutsch" },
			],
			defaultLanguage: "en",
			state: "missing",
		},
	],
	heard: [{ id: "vi", name: "Tiếng Việt" }],
	default: { engine: "supertonic", voice: "supertonic-F1", language: "en" },
};

/** What a pi-speech says of itself, and of its models once they are there. */
export const OURS = { ok: true, server: "pi-speech", version: "0.2.0", api: 1 };
export const READY = { state: "ready", done: 10, total: 10, error: null };

/** A tiny WAV: a header and four samples. */
export const FAKE_WAV = (() => {
	const data = Buffer.alloc(8);
	const header = Buffer.alloc(44);
	header.write("RIFF", 0);
	header.writeUInt32LE(36 + data.length, 4);
	header.write("WAVEfmt ", 8);
	header.writeUInt32LE(16, 16);
	header.writeUInt16LE(1, 20);
	header.writeUInt16LE(1, 22);
	header.writeUInt32LE(16000, 24);
	header.writeUInt32LE(32000, 28);
	header.writeUInt16LE(2, 32);
	header.writeUInt16LE(16, 34);
	header.write("data", 36);
	header.writeUInt32LE(data.length, 40);
	return Buffer.concat([header, data]);
})();

export type FakeSpeech = {
	readonly url: string;
	readonly rooms: RoomConnection[];
	/** The bodies `/speak` got. */
	readonly spoken: unknown[];
	/** What `/health` and `/models` answer: changed by a test. */
	health: unknown;
	models: unknown;
	/** The Qwen voices: how far they are, and those made (as `/voices` takes them). */
	qwen: string;
	supertonic: string;
	readonly made: Map<string, { name: string; text: string; audio: string }>;
	close(): Promise<void>;
};

/** Starts the stand-in on a free port of 127.0.0.1, taking `token`. */
export async function fakeSpeech(token: string): Promise<FakeSpeech> {
	const rooms: RoomConnection[] = [];
	const spoken: unknown[] = [];
	const authorized = (request: IncomingMessage) => request.headers.authorization === `Bearer ${token}`;
	const made: FakeSpeech["made"] = new Map();
	const told = {
		health: OURS as unknown,
		models: READY as unknown,
		qwen: "missing",
		supertonic: "ready",
	};
	/** Its body. */
	const bodyOf = async (request: IncomingMessage) => {
		const chunks: Buffer[] = [];
		for await (const chunk of request) chunks.push(chunk as Buffer);
		return Buffer.concat(chunks);
	};
	const server = createServer(async (request, response) => {
		const json = (value: unknown) =>
			response.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify(value));
		if (request.url === "/health") {
			json(told.health);
			return;
		}
		if (!authorized(request)) {
			response.writeHead(401).end();
			return;
		}
		if (request.method === "GET" && request.url === "/voices") {
			const [quick, qwen] = FAKE_VOICES.engines;
			const voices = [...made].map(([id, { name }]) => ({
				id,
				name,
				made: true,
				language: /-(de|en)$/.exec(id)?.[1] ?? "",
			}));
			json({ ...FAKE_VOICES, engines: [quick, { ...qwen, voices, state: told.qwen }] });
			return;
		}
		if (request.url?.startsWith("/models/")) {
			if (request.url === "/models/download") {
				const { parts } = JSON.parse((await bodyOf(request)).toString("utf8")) as { parts: string[] };
				if (parts.includes("qwen") && told.qwen === "missing") told.qwen = "downloading";
				if (parts.includes("supertonic") && told.supertonic === "missing") told.supertonic = "downloading";
			}
			if (request.url === "/models/qwen/download") told.qwen = "checking";
			if (request.url === "/models/qwen/accept") told.qwen = "ready";
			if (request.method === "DELETE")
				told[request.url.slice("/models/".length) as "qwen" | "supertonic"] = "missing";
			json({});
			return;
		}
		if (request.method === "POST" && request.url === "/transcribe") {
			json({ text: `heard ${(await bodyOf(request)).length} bytes` });
			return;
		}
		if (request.method === "POST" && request.url === "/voices") {
			const voice = JSON.parse((await bodyOf(request)).toString("utf8")) as {
				name: string;
				text: string;
				audio: string;
			};
			if (voice.audio === "") {
				response.writeHead(400).end(JSON.stringify({ error: "the recording is silent" }));
				return;
			}
			const id = `qwen-${made.size}abc`;
			made.set(id, voice);
			json({ id, name: voice.name, made: true });
			return;
		}
		if (request.method === "DELETE" && request.url?.startsWith("/voices/")) {
			response.writeHead(made.delete(request.url.slice("/voices/".length)) ? 204 : 404).end();
			return;
		}
		if (request.method === "GET" && request.url === "/models") {
			const part = (state: string) => ({ state, done: 1, total: 4, error: null, speed: { factor: 1.4, first: 1 } });
			const parts = {
				parakeet: part("ready"),
				supertonic: part(told.supertonic),
				qwen: part(told.qwen),
			};
			json(told.models === READY ? { ...READY, parts } : told.models);
			return;
		}
		if (request.method === "POST" && request.url === "/speak") {
			spoken.push(JSON.parse((await bodyOf(request)).toString("utf8")));
			response.writeHead(200, { "Content-Type": "audio/wav" }).end(FAKE_WAV);
			return;
		}
		response.writeHead(404).end();
	});
	const sockets = new WebSocketServer({ noServer: true });
	server.on("upgrade", (request, socket, head) => {
		if (!/^\/room(\?|$)/.test(request.url ?? "") || !authorized(request)) {
			socket.end("HTTP/1.1 401 Unauthorized\r\n\r\n");
			return;
		}
		sockets.handleUpgrade(request, socket, head, (ws) => {
			const header = (name: string) => {
				const value = request.headers[name];
				return Array.isArray(value) ? value[0] : value;
			};
			const connection: RoomConnection = {
				headers: {
					room: header("x-room"),
					id: header("x-participant-id"),
					name: header("x-participant-name"),
					role: header("x-participant-role"),
				},
				quiet: request.url!.includes("quiet=1"),
				commands: [],
				audioBytes: 0,
			};
			rooms.push(connection);
			const me = {
				id: connection.headers.id ?? "",
				name: connection.headers.name ?? "",
				role: "owner",
				connections: 1,
			};
			ws.send(
				JSON.stringify({
					type: "welcome",
					room: connection.headers.room,
					you: { ...me, connectionId: "c1" },
					members: [me],
					tts: { engine: "supertonic", voice: "supertonic-F1", speed: null },
					current: null,
					micSampleRate: 16000,
				}),
			);
			ws.on("message", (data, binary) => {
				if (binary) {
					connection.audioBytes += (data as Buffer).length;
					ws.send(JSON.stringify({ type: "final", text: "hello there", ms: 5 }));
					return;
				}
				const command = JSON.parse(data.toString()) as { type?: string; id?: string };
				connection.commands.push(command);
				if (command.type === "speak") {
					ws.send(
						JSON.stringify({
							type: "tts_start",
							id: command.id,
							engine: "supertonic",
							voice: "supertonic-F1",
							sampleRate: 16000,
						}),
					);
					// Kind 1 (the agent's speech), the id, a pad byte when 2 + its length is odd, then PCM.
					const id = Buffer.from(command.id ?? "", "ascii");
					const pad = (2 + id.length) % 2 === 1 ? Buffer.alloc(1) : Buffer.alloc(0);
					ws.send(Buffer.concat([Buffer.from([1, id.length]), id, pad, Buffer.alloc(320)]), { binary: true });
					ws.send(JSON.stringify({ type: "tts_done", id: command.id, cancelled: false }));
				}
			});
		});
	});
	server.listen(0, "127.0.0.1");
	await once(server, "listening");
	const { port } = server.address() as AddressInfo;
	return Object.assign(told, {
		url: `http://127.0.0.1:${port}`,
		rooms,
		spoken,
		made,
		close: async () => {
			for (const client of sockets.clients) client.terminate();
			sockets.close();
			server.closeAllConnections();
			server.close();
			await once(server, "close").catch(() => {});
		},
	});
}
