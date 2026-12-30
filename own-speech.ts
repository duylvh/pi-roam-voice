// "Run it here": the speech server that ships with the plugin (`own-process.ts`), kept running for as long as the Pi
// runs while the Speech service says so (`VoiceStore`'s `own`), and what it is doing (`OwnSpeech`).

import { access } from "node:fs/promises";
import { join } from "node:path";
import { pluginFile } from "@earendil-works/chord/plugins";
import { contribute, type FacetHost, method, num, type PiRoamPrincipal, until } from "@earendil-works/pi-roam/v1";
import { ServerRuntime } from "@earendil-works/pi-roam/v1/server";
import { OwnProgress } from "./contract.ts";
import { downloadOf } from "./executables.ts";
import { type Download, executableName, OFF, type OwnAddress, OwnProcess } from "./own-process.ts";
import { voicePlugin } from "./plugin.ts";
import { VoiceStore } from "./store.ts";

/** What the plugin's own speech server is doing (on the server, for as long as the Pi runs). */
export const OwnSpeech = voicePlugin.local("own-speech", {
	version: 2,
	params: {},
	members: {
		progress: OwnProgress,
		/** How many bytes its models take on the disk; 0: none are there. */
		stored: num(),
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

/** Serves `OwnSpeech` on `host` and holds it from the server's start. */
export function serveOwnSpeech(host: FacetHost<PiRoamPrincipal>): void {
	host.serve(OwnSpeech, (_params, self) => {
		const runtime = self.registry(ServerRuntime);
		const store = self.get(VoiceStore, {});
		const rows = self.liveQuery(store.own.all, {}, { first: 1 });
		const wanted = self.derive([rows], ([{ rows: found }]) => found[0]?.on ?? false);
		const progress = self.writable<OwnProgress>({ ...OFF, supported: false });
		const stored = self.writable(0);
		const count = async (process: OwnProcess) => {
			const bytes = await process.stored();
			if (current === process) stored.set(bytes);
		};
		const own = self.open(
			async () => {
				const file = await executable();
				let phase: OwnProgress["phase"] = "off";
				const process = new OwnProcess({
					file,
					// The cache: all of it can be downloaded again.
					folder: join(runtime.value.cacheDir, "badlogic.voice"),
					onProgress: (next) => {
						// Unloaded, it still tells that it stopped: nobody listens any more.
						if (current !== process) return;
						// The phase alone says when the files changed for good; a download's own progress is `progress`.
						if (next.phase !== phase) void count(process).catch(() => {}); // unloaded meanwhile: nobody reads it
						phase = next.phase;
						progress.set({ ...next, supported: file !== undefined });
					},
					log: (line) => console.log(`[badlogic.voice speech] ${line}`),
				});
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
				own.value.want(now);
				await until(wanted, (next) => next !== now, ctx);
			}
		});
		return {
			progress: self.derive([progress], ([value]) => value),
			stored: self.derive([stored], ([value]) => value),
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
