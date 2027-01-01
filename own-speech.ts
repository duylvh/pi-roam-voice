// "Run it here": the speech server that ships with the plugin (`own-process.ts`), kept running for as long as the Pi
// runs while the Speech service says so (`VoiceStore`'s `own`), and what it is doing (`OwnSpeech`).

import { access, readFile } from "node:fs/promises";
import { join } from "node:path";
import { pluginFile } from "@earendil-works/chord/plugins";
import {
	arr,
	contribute,
	type FacetHost,
	method,
	num,
	obj,
	oneOf,
	type PiRoamPrincipal,
	until,
} from "@earendil-works/pi-roam/v1";
import { ServerRuntime } from "@earendil-works/pi-roam/v1/server";
import { OwnProgress, PARTS, type Part, type PartState, PartStates } from "./contract.ts";
import { downloadOf } from "./executables.ts";
import { type Download, executableName, OFF, type OwnAddress, OwnProcess } from "./own-process.ts";
import { NO_PARTS, UNKNOWN } from "./parts.ts";
import { voicePlugin } from "./plugin.ts";
import { VoiceStore } from "./store.ts";

/** What the plugin's own speech server is doing (on the server, for as long as the Pi runs). */
export const OwnSpeech = voicePlugin.local("own-speech", {
	version: 3,
	params: {},
	members: {
		progress: OwnProgress,
		/** How far each part is, while it isn't ready. */
		parts: PartStates,
		/** How many bytes its models take on the disk; 0: none are there. */
		stored: num(),
		/** Has `parts` downloaded, from now on. */
		choose: method(obj({ parts: arr(oneOf(...PARTS)) })),
		tryAgain: method(),
		/** Stops it and deletes its models. */
		removeModels: method(),
	},
});

/** The one running (its token never leaves this module's callers on the server). */
let current: OwnProcess | undefined;

/** Its address and token, once it can speak and listen. */
export const ownAddress = (): OwnAddress | undefined => current?.address;

/**
 * Its file for this system: the plugin's own (`bin/`, on the `release` branch), or where to fetch it for a plugin
 * installed from the source (`executables.ts`); `undefined` where there is none for the system.
 */
async function executable(): Promise<string | Download | undefined> {
	const name = executableName();
	if (name === undefined) return undefined;
	const file = pluginFile(`bin/${name}`);
	return access(file).then(
		() => file,
		() => downloadOf(name),
	);
}

/** Whether this machine's processor may be fast enough for Qwen, as far as can be told before trying: AVX2, or Apple's. */
export async function fitsQwen(): Promise<boolean> {
	if (process.arch === "arm64") return process.platform === "darwin";
	if (process.arch !== "x64") return false;
	if (process.platform !== "linux") return true;
	return /\bavx2\b/.test(await readFile("/proc/cpuinfo", "utf8").catch(() => "avx2"));
}

/** The parts chosen, from the store's row; before one could choose, the recognizer and Supertonic. */
export function wantedOf(rows: readonly { readonly parts: readonly string[] }[]): Part[] {
	const [row] = rows;
	return row === undefined ? ["parakeet", "supertonic"] : PARTS.filter((part) => row.parts.includes(part));
}

/** Serves `OwnSpeech` on `host` and holds it from the server's start. */
export function serveOwnSpeech(host: FacetHost<PiRoamPrincipal>): void {
	host.serve(OwnSpeech, (_params, self) => {
		const runtime = self.registry(ServerRuntime);
		const store = self.get(VoiceStore, {});
		const rows = self.liveQuery(store.own.all, {}, { first: 1 });
		const wanted = self.derive([rows], ([{ rows: found }]) => found[0]?.on ?? false);
		const progress = self.writable<OwnProgress>({ ...OFF, supported: false });
		const parts = self.writable<PartStates>(NO_PARTS);
		const stored = self.writable(0);
		const count = async (process: OwnProcess) => {
			const bytes = await process.stored();
			if (current === process) stored.set(bytes);
		};
		const own = self.open(
			async () => {
				const file = await executable();
				const missing: PartState = { ...UNKNOWN, state: "missing" };
				const none: PartStates = {
					parakeet: missing,
					supertonic: missing,
					qwen: (await fitsQwen()) ? missing : { ...UNKNOWN, state: "unsupported" },
				};
				let phase: OwnProgress["phase"] = "off";
				const process = new OwnProcess({
					file,
					// The cache: all of it can be downloaded again.
					folder: join(runtime.value.cacheDir, "badlogic.voice"),
					voices: join(runtime.value.dataDir, "badlogic.voice", "voices"),
					onParts: (next) => {
						if (current === process) parts.set(next);
					},
					onProgress: (next) => {
						// Unloaded, it still tells that it stopped: nobody listens any more.
						if (current !== process) return;
						// The phase alone says when the files changed for good; a download's own progress is `progress`.
						if (next.phase !== phase) void count(process).catch(() => {}); // unloaded meanwhile: nobody reads it
						phase = next.phase;
						if (next.phase === "off") parts.set(none);
						progress.set({ ...next, supported: file !== undefined });
					},
					log: (line) => console.log(`[badlogic.voice speech] ${line}`),
				});
				parts.set(none);
				progress.set({ ...OFF, supported: file !== undefined });
				current = process;
				await count(process);
				return process;
			},
			async (process) => {
				if (current === process) current = undefined;
				await process.close();
			},
		);
		self.onLive(async (ctx) => {
			for (;;) {
				const now = wanted.value;
				// Read anew: what was chosen is written with this, and may not have been told yet.
				if (now) own.value.choose(wantedOf((await store.wants.all.page({}, 1, ctx)).items));
				own.value.want(now);
				await until(wanted, (next) => next !== now, ctx);
			}
		});
		return {
			progress: self.derive([progress], ([value]) => value),
			parts: self.derive([parts], ([value]) => value),
			stored: self.derive([stored], ([value]) => value),
			choose: async ({ parts: next }) => {
				own.value.choose(next);
				return null;
			},
			tryAgain: async () => {
				own.value.retry();
				return null;
			},
			removeModels: async () => {
				await own.value.removeModels();
				await count(own.value);
				return null;
			},
		};
	});
	// Held from the start: voice mode is there before anybody looks.
	contribute(host, voicePlugin.id("own-speech-held"), (self) => {
		self.get(OwnSpeech, {});
	});
}
