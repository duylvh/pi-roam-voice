// Written by scripts/pin-executables.mjs after a release: the speech server's files, as CI built and tried them, for a
// plugin installed from the source, which comes without `bin/`. Each is fetched once, after the voices' licence was
// accepted, and runs only when it is the very file named here.

import type { Download } from "./own-process.ts";

/** The `release` branch's commit they are in (v0.4.0-tinyasr.1, from 43c94c26efebc7c3be6762df82a74ea874ecb383). */
const COMMIT = "fe858415169713159328733c9542f9c28926bd04";

/** Their length and sha256, by their name (`executableName`). */
const FILES: Readonly<Record<string, Omit<Download, "url">>> = {
	"pi-speech-darwin-arm64": {
		size: 9_887_664,
		sha256: "186a3d98a2b500d125c6d90b4e2dcecf79baae351c95027ed99efe6b96f45796",
	},
	"pi-speech-darwin-x64": {
		size: 11_471_696,
		sha256: "bbcc3518cd2e53a24364aabd901b952e7e5dc60aa794e1daf141c7dbb2631426",
	},
	"pi-speech-linux-arm64": {
		size: 9_967_248,
		sha256: "6ee1eaaa94c6659e8bd8bc063e85d0a9dbfaf491cfcb2a9a6c7f523c02d5700c",
	},
	"pi-speech-linux-x64": {
		size: 12_556_488,
		sha256: "2bd9c6cc11e48f87bd9b75f119711e4de8586c62ea910d8b212eca4a3888a2fe",
	},
	"pi-speech-windows-arm64.exe": {
		size: 10_890_752,
		sha256: "4ca515428ba1eeb118e7a92872bae9aed9b252f48212c7d050a866b7ecc8d5b2",
	},
	"pi-speech-windows-x64.exe": {
		size: 13_481_984,
		sha256: "e5d8983261376404a733524203b12d5ea806beab69efd28eb5425f75dd713bea",
	},
};

/** Where file `name` is fetched and what it must be; none for a system there is no file for. */
export function downloadOf(name: string): Download | undefined {
	const file = Object.hasOwn(FILES, name) ? FILES[name] : undefined;
	return file && { url: `https://raw.githubusercontent.com/duylvh/pi-roam-voice/${COMMIT}/bin/${name}`, ...file };
}
