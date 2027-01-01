// A stand-in of the plugin's own speech server (`bin/pi-speech-…`): the same command line, first line, token, download
// report by part (three asks long, kept in the data folder) and `/voices`. `POST /die` ends it, `<data>/fail` holds what a
// download fails with. It leaves its process id in `<data>/pids`.
import { appendFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { join } from "node:path";

const args = process.argv.slice(2);
const data = args[args.indexOf("--data") + 1];
if (args[0] !== "serve" || !args.includes("--with-parent") || process.env.VOICE_TOKEN?.length !== 64) process.exit(2);
if (Object.keys(process.env).some((name) => name.startsWith("npm_") || name === "SECRET_OF_THE_PI")) process.exit(3);
mkdirSync(data, { recursive: true });
appendFileSync(join(data, "pids"), `${process.pid}\n`);
/** Each part, 150 bytes, 50 an ask. */
const parts = Object.fromEntries(
	["parakeet", "supertonic", "qwen"].map((name) => {
		const there = existsSync(join(data, name));
		return [name, { state: there ? "ready" : "missing", done: there ? 150 : 0, total: 150, error: null }];
	}),
);
const VOICES = {
	engines: [
		{
			id: "supertonic",
			name: "Supertonic 3",
			streaming: false,
			sampleRate: 44100,
			voices: [{ id: "supertonic-F1", name: "Female 1" }],
			languages: [{ id: "en", name: "English" }],
			defaultLanguage: "en",
		},
	],
	default: { engine: "supertonic", voice: "supertonic-F1", language: "en" },
};
const server = createServer((request, response) => {
	const answer = (status, value) =>
		response.writeHead(status, { "Content-Type": "application/json" }).end(JSON.stringify(value));
	if (request.url === "/health") return answer(200, { ok: true, server: "pi-speech", version: "0.2.0", api: 1 });
	if (request.headers.authorization !== `Bearer ${process.env.VOICE_TOKEN}`) return answer(401, {});
	if (request.url === "/voices") return answer(200, VOICES);
	if (request.url === "/die") process.exit(1);
	if (request.url === "/models/download") {
		let body = "";
		request.on("data", (chunk) => {
			body += chunk;
		});
		request.on("end", () => {
			for (const name of JSON.parse(body).parts)
				if (parts[name].state !== "ready") Object.assign(parts[name], { state: "downloading", error: null });
			answer(202, { parts });
		});
		return;
	}
	if (request.method === "DELETE") {
		const name = request.url.slice("/models/".length);
		rmSync(join(data, name), { force: true });
		Object.assign(parts[name], { state: "missing", done: 0 });
	} else
		for (const [name, part] of Object.entries(parts)) {
			if (part.state !== "downloading") continue;
			part.done += 50;
			if (existsSync(join(data, "fail")))
				Object.assign(part, { state: "failed", done: 0, error: readFileSync(join(data, "fail"), "utf8") });
			else if (part.done === part.total) {
				writeFileSync(join(data, name), "x".repeat(10));
				part.state = "ready";
			}
		}
	answer(200, { parts });
});
server.listen(0, "127.0.0.1", () => console.log(JSON.stringify({ listening: server.address().port })));
process.stdin.resume().on("end", () => process.exit(0));
