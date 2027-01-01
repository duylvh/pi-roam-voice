// The speech server that ships with the plugin (`bin/`, built from pi-speech), as a process of the Pi's server: it
// listens on this machine only, on a free port, with a token made for each start; it ends with the Pi (its standard
// input closes), and one that dies is started again. Its models are downloaded once, on its own, into the Pi's cache.

import { type ChildProcess, spawn } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { access, mkdir, readdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { createInterface } from "node:readline";
import type { Part, PartStates } from "./contract.ts";
import { isUsable, partsOf, together } from "./parts.ts";

/** How long the server may take to listen, and to answer or end when asked. */
const START_MS = 30_000;
const ANSWER_MS = 10_000;
const STOP_MS = 3_000;

/** How long its file may take to arrive (6 MB). */
const FETCH_MS = 10 * 60_000;

/** How often its download is asked about. */
const POLL_MS = 1_000;

/** The wait before a dead server is started again: doubled each time, from the first again once one ran a minute. */
const FIRST_RETRY_MS = 1_000;
const LAST_RETRY_MS = 60_000;
const STEADY_MS = 60_000;

/** What of the Pi's environment the server gets: what a system or a network needs, never the Pi's own secrets. */
const PASSED =
	/^(SystemRoot|windir|TEMP|TMP|TMPDIR|HOME|USERPROFILE|LOCALAPPDATA|https?_proxy|no_proxy|all_proxy|VOICE_\w+)$/i;

/** Where the server is and what it is doing: `total` and `done` in bytes, while it downloads. */
export type OwnProgress = {
	readonly phase: "off" | "starting" | "downloading" | "ready" | "failed";
	readonly done: number;
	readonly total: number;
	readonly problem: string | null;
};

export const OFF: OwnProgress = { phase: "off", done: 0, total: 0, problem: null };

/** A running server's address on this machine and its token. */
export type OwnAddress = { readonly url: string; readonly token: string };

/** The server's file in `bin/` for a system, `undefined` where none is built. Linux's needs no libc: musl has it too. */
export function executableName(platform: string = process.platform, arch: string = process.arch): string | undefined {
	const system = { linux: "linux", android: "android", darwin: "darwin", win32: "windows" }[platform];
	if (system === undefined || (arch !== "x64" && arch !== "arm64")) return undefined;
	return `pi-speech-${system}-${arch}${platform === "win32" ? ".exe" : ""}`;
}

/** A server's file to fetch where the plugin came without it: where from, how long it is and its content's sha256. */
export type Download = { readonly url: string; readonly size: number; readonly sha256: string };

/** What the whole download is about, the server's file being a fraction of its models: it shows as 0 % of this. */
const ALL_BYTES = 1.13e9;

/** A file's name in `bin/` by its content (`sha256`, in hex). */
const nameOf = (sha256: string, exe: boolean) => `pi-speech-${sha256.slice(0, 16)}${exe ? ".exe" : ""}`;

const sumOf = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");

/** Puts `bytes` at `folder`/`name`, executable, whole or not at all. */
async function put(folder: string, name: string, bytes: Uint8Array): Promise<void> {
	const part = join(folder, `${name}.${randomBytes(4).toString("hex")}.part`);
	try {
		await writeFile(part, bytes, { mode: 0o755 });
		await rename(part, join(folder, name));
	} finally {
		await rm(part, { force: true });
	}
}

/** Removes every file of `folder` but `name`. One still running stays (Windows), until the next start. */
async function onlyIn(folder: string, name: string): Promise<void> {
	for (const other of await readdir(folder))
		if (other !== name) await rm(join(folder, other), { force: true }).catch(() => {});
}

/**
 * The server's file that `download` names, in `folder`: fetched once, and used only when its length and its sha256 are
 * the ones written in the plugin's source; one there already is checked the same way. `progress` tells the bytes here.
 */
export async function downloaded(
	{ url, size, sha256 }: Download,
	folder: string,
	progress: (done: number) => void = () => {},
	signal?: AbortSignal,
): Promise<string> {
	const name = nameOf(sha256, url.endsWith(".exe"));
	const path = join(folder, name);
	await mkdir(folder, { recursive: true });
	const there = await readFile(path).catch(() => undefined);
	if (there === undefined || sumOf(there) !== sha256) {
		try {
			const late = AbortSignal.timeout(FETCH_MS);
			const reply = await fetch(url, { signal: signal === undefined ? late : AbortSignal.any([signal, late]) });
			if (!reply.ok || reply.body === null) throw new Error(`the server answered ${reply.status}`);
			const chunks: Uint8Array[] = [];
			let done = 0;
			for await (const chunk of reply.body) {
				done += chunk.byteLength;
				if (done > size) throw new Error("it is longer than expected");
				chunks.push(chunk);
				progress(done);
			}
			if (done < size) throw new Error("the connection ended early");
			const bytes = Buffer.concat(chunks);
			const sum = sumOf(bytes);
			if (sum !== sha256) throw new Error(`its checksum is ${sum}, not ${sha256}`);
			await put(folder, name, bytes);
		} catch (error) {
			const { message, cause } = error as Error;
			const why = cause instanceof Error ? `${message}: ${cause.message}` : message;
			throw new Error(`downloading ${url.slice(url.lastIndexOf("/") + 1)}: ${why}`, { cause: error });
		}
	}
	await onlyIn(folder, name);
	return path;
}

/**
 * A copy of `file` in `folder`, by its content, made once: the plugin's own file may be replaced while the server runs
 * (Windows refuses that), and may have lost its executable bit. Copies of other contents are removed.
 */
export async function installed(file: string, folder: string): Promise<string> {
	const bytes = await readFile(file);
	const name = nameOf(sumOf(bytes), file.endsWith(".exe"));
	const path = join(folder, name);
	await mkdir(folder, { recursive: true });
	await access(path).catch(() => put(folder, name, bytes));
	await onlyIn(folder, name);
	return path;
}

type OwnOptions = {
	/** The server's file, or where to fetch it; `undefined`: none for this system. */
	readonly file: string | Download | undefined;
	/** Its own folder: `bin/` (its copy) and `models/`. */
	readonly folder: string;
	/** Where the voices people make are kept: never in a folder that may be emptied. */
	readonly voices: string;
	/** How far each part is, told while it isn't ready. */
	readonly onParts: (parts: PartStates) => void;
	readonly onProgress: (progress: OwnProgress) => void;
	readonly log: (line: string) => void;
	readonly firstRetryMs?: number;
};

/** Keeps the server running while it is wanted (`want`), telling each change (`onProgress`). */
export class OwnProcess {
	readonly #options: OwnOptions;
	#wanted = false;
	#parts: readonly Part[] = [];
	#closed = false;
	#progress = OFF;
	#address: OwnAddress | undefined;
	#child: ChildProcess | undefined;
	/** Its file is being fetched. */
	#fetching: AbortController | undefined;
	#running: Promise<void> | undefined;
	#wake: () => void = () => {};
	/** Its models are being removed: nothing starts meanwhile. */
	#removal: Promise<void> | undefined;

	constructor(options: OwnOptions) {
		this.#options = options;
	}

	/** The folder of its models, nobody else's. */
	get #modelsFolder(): string {
		return join(this.#options.folder, "models");
	}

	/** The server's address once it can speak and listen. */
	get address(): OwnAddress | undefined {
		return this.#progress.phase === "ready" ? this.#address : undefined;
	}

	/** What it is to have downloaded, from now on. */
	choose(parts: readonly Part[]): void {
		this.#parts = parts;
		this.#wake();
	}

	/** Starts the server, or stops it. */
	want(wanted: boolean): void {
		if (this.#closed || wanted === this.#wanted) return;
		this.#wanted = wanted;
		this.#wake();
		if (wanted) this.#start();
		else void this.#stop();
	}

	#start(): void {
		if (this.#removal !== undefined) return;
		this.#running ??= this.#run().finally(() => {
			this.#running = undefined;
		});
	}

	/** Stops the server and deletes its models. One wanted again meanwhile starts once they are gone. */
	removeModels(): Promise<void> {
		this.#removal ??= (async () => {
			this.want(false);
			await this.#running;
			await rm(this.#modelsFolder, { recursive: true, force: true, maxRetries: 5 });
		})().finally(() => {
			this.#removal = undefined;
			if (this.#wanted) this.#start();
		});
		return this.#removal;
	}

	/** How many bytes its models take, a broken download's parts included. */
	async stored(): Promise<number> {
		const entries = await readdir(this.#modelsFolder, { recursive: true, withFileTypes: true }).catch(() => []);
		const sizes = entries
			.filter((entry) => entry.isFile())
			.map((entry) =>
				stat(join(entry.parentPath, entry.name)).then(
					({ size }) => size,
					() => 0,
				),
			);
		return (await Promise.all(sizes)).reduce((sum, size) => sum + size, 0);
	}

	/** Tries again now: a failed download, or a server waiting to be started again. */
	retry(): void {
		this.#wake();
	}

	async close(): Promise<void> {
		this.want(false);
		this.#closed = true;
		await this.#running;
	}

	#say(phase: OwnProgress["phase"], change: Partial<OwnProgress> = {}): void {
		this.#progress = { ...OFF, phase, ...change };
		this.#options.onProgress(this.#progress);
	}

	/** Waits `ms`, or until something is asked of the keeper. */
	#pause(ms: number): Promise<void> {
		return new Promise((resolve) => {
			const timer = setTimeout(resolve, ms);
			this.#wake = () => {
				clearTimeout(timer);
				resolve();
			};
		});
	}

	async #run(): Promise<void> {
		const first = this.#options.firstRetryMs ?? FIRST_RETRY_MS;
		let wait = first;
		while (this.#wanted) {
			const started = Date.now();
			let problem: string;
			try {
				this.#say("starting");
				problem = await this.#serve();
			} catch (error) {
				problem = error instanceof Error ? error.message : String(error);
			}
			await this.#stop();
			if (!this.#wanted || this.#removal !== undefined) break;
			if (Date.now() - started > STEADY_MS) wait = first;
			this.#options.log(`the speech server stopped (${problem}); starting it again in ${wait / 1000} s`);
			this.#say("failed", { problem });
			await this.#pause(wait);
			wait = Math.min(wait * 2, LAST_RETRY_MS);
		}
		this.#say("off");
	}

	/** Runs one server until it ends or isn't wanted: why it ended. */
	async #serve(): Promise<string> {
		const { file, folder, log } = this.#options;
		if (file === undefined) throw new Error(`there is no speech server for ${process.platform} ${process.arch}`);
		const path = await this.#executable(file, join(folder, "bin"));
		const token = randomBytes(32).toString("hex");
		const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => PASSED.test(name)));
		if (!this.#wanted) return "not wanted";
		const child = spawn(path, ["serve", "--with-parent", "--data", this.#modelsFolder], {
			env: { ...env, VOICE_TOKEN: token, HOST: "127.0.0.1", PORT: "0", VOICE_FOLDER: this.#options.voices },
			stdio: ["pipe", "pipe", "pipe"],
			windowsHide: true,
		});
		this.#child = child;
		// A write to a process that is gone fails here, not as an uncaught error.
		child.stdin.on("error", () => {});
		let last = "";
		createInterface({ input: child.stderr }).on("line", (line) => {
			last = line;
			log(line);
		});
		const ended = new Promise<string>((resolve) => {
			child.once("error", (error) => resolve(error.message));
			child.once("exit", (code, signal) => resolve(last || `exit ${code ?? signal}`));
		});
		const port = await Promise.race([
			ended.then((why) => Promise.reject(new Error(why))),
			listening(child),
			this.#late(START_MS, "the speech server did not start"),
		]);
		this.#address = { url: `http://127.0.0.1:${port}`, token };
		let over: string | undefined;
		void ended.then((why) => {
			over = why;
			this.#wake();
		});
		await this.#models(() => over !== undefined);
		return over ?? (await ended);
	}

	/** The server's file, ready to run: the plugin's own, or fetched (stopped when the server isn't wanted any more). */
	async #executable(file: string | Download, folder: string): Promise<string> {
		if (typeof file === "string") return installed(file, folder);
		const stopped = new AbortController();
		this.#fetching = stopped;
		let told = 0;
		const tell = (done: number) => {
			if (Date.now() - told < POLL_MS) return;
			told = Date.now();
			this.#say("downloading", { done, total: ALL_BYTES });
		};
		try {
			return await downloaded(file, folder, tell, stopped.signal);
		} finally {
			this.#fetching = undefined;
		}
	}

	#late(ms: number, why: string): Promise<never> {
		return new Promise((_, reject) => setTimeout(() => reject(new Error(why)), ms).unref());
	}

	/** Has the wanted parts downloaded and tells how far they are, until it can hear and speak, or `over`. */
	async #models(over: () => boolean): Promise<void> {
		let asked = "";
		while (this.#wanted && !over()) {
			const wanted = this.#parts;
			const report = await this.#ask("GET", "/models").catch((error: Error) => {
				if (over()) return undefined;
				throw error;
			});
			if (report === undefined) return;
			const parts = partsOf(report);
			this.#options.onParts(parts);
			// Each once; what failed again only after a while, or when asked.
			const due = wanted.filter((part) => ["missing", "failed"].includes(parts[part].state));
			const asks = due.length > 0 && due.join() !== asked;
			if (asks) {
				await this.#ask("POST", "/models/download", { parts: due });
				asked = due.join();
			}
			// What else is wanted goes on without it.
			if (isUsable(parts)) return this.#say("ready");
			const { done, total, problem } = together(parts, wanted);
			if (!asks && due.some((part) => parts[part].state === "failed")) {
				this.#say("failed", { done, total, problem: problem ?? "the download failed" });
				await this.#pause(LAST_RETRY_MS);
				asked = "";
				continue;
			}
			this.#say("downloading", { done, total });
			await this.#pause(POLL_MS);
		}
	}

	async #ask(method: string, path: string, body?: unknown) {
		const { url, token } = this.#address!;
		const reply = await fetch(`${url}${path}`, {
			method,
			headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
			body: body === undefined ? null : JSON.stringify(body),
			signal: AbortSignal.timeout(ANSWER_MS),
		});
		if (!reply.ok) throw new Error(`the speech server answered HTTP ${reply.status}`);
		return (await reply.json()) as unknown;
	}

	/** Ends the server: asked by closing its input, killed when it doesn't. */
	async #stop(): Promise<void> {
		this.#fetching?.abort();
		const child = this.#child;
		this.#child = undefined;
		this.#address = undefined;
		if (child === undefined || child.pid === undefined || child.exitCode !== null || child.signalCode !== null)
			return;
		const ended = new Promise<void>((resolve) => child.once("exit", () => resolve()));
		child.stdin?.end();
		const timer = setTimeout(() => child.kill("SIGKILL"), STOP_MS);
		await ended;
		clearTimeout(timer);
	}
}

/** The port the server says it listens on, its first line. */
function listening(child: ChildProcess): Promise<number> {
	return new Promise((resolve, reject) => {
		createInterface({ input: child.stdout! }).once("line", (line) => {
			try {
				const port = (JSON.parse(line) as { listening?: unknown }).listening;
				if (typeof port !== "number") throw new Error();
				resolve(port);
			} catch {
				reject(new Error(`the speech server said ${JSON.stringify(line.slice(0, 200))}`));
			}
		});
	});
}
