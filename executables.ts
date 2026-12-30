// Written by scripts/pin-executables.mjs after a release: the speech server's files, as CI built and tried them, for a
// plugin installed from the source, which comes without `bin/`. Each is fetched once, after the voices' licence was
// accepted, and runs only when it is the very file named here.

import type { Download } from "./own-process.ts";

/** The `release` branch's commit they are in (v0.2.0, from 73ac44f1bdf9a855eb6e578b295ac4129e87b6ff). */
const COMMIT = "528bc0edfc2f59181224c3976e2149689a624104";

/** Their length and sha256, by their name (`executableName`). */
const FILES: Readonly<Record<string, Omit<Download, "url">>> = {
	"pi-speech-darwin-arm64": {
		size: 5_247_520,
		sha256: "74b76deab37b8144e058fdeac2f3c0d4088d5a81a1b843e7ee05f8658fcbeaf3",
	},
	"pi-speech-darwin-x64": {
		size: 5_649_344,
		sha256: "42b932b269301e540fd4b324c54265a5ee6c5a632e4d939b41e26fc0f0647480",
	},
	"pi-speech-linux-arm64": {
		size: 5_379_536,
		sha256: "6c3f47b2f9faaf23b97d2e3728584dd264298d4d5747456c1c23720108fc9f30",
	},
	"pi-speech-linux-x64": {
		size: 6_113_256,
		sha256: "8f564fcf2f401bce6719d6d41fbcc6d463c518d79bfba6803264ad5d2e57cbfd",
	},
	"pi-speech-windows-arm64.exe": {
		size: 5_718_528,
		sha256: "5b9f9a9c8c0506c61b5864a38eccfb22b2c2d464c8e1b1bfa904d239d936177e",
	},
	"pi-speech-windows-x64.exe": {
		size: 6_457_856,
		sha256: "1c7adb445f56168467bfe8304900a56eacf7942e08e79b4cf06f583fa91537ef",
	},
};

/** Where file `name` is fetched and what it must be; none for a system there is no file for. */
export function downloadOf(name: string): Download | undefined {
	const file = Object.hasOwn(FILES, name) ? FILES[name] : undefined;
	return file && { url: `https://raw.githubusercontent.com/duylvh/pi-roam-voice/${COMMIT}/bin/${name}`, ...file };
}
