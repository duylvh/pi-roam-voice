// Written by scripts/pin-executables.mjs after a release: the speech server's files, as CI built and tried them, for a
// plugin installed from the source, which comes without `bin/`. Each is fetched once, after the voices' licence was
// accepted, and runs only when it is the very file named here.

import type { Download } from "./own-process.ts";

/** The `release` branch's commit they are in (v0.4.0, from 47cffc44662b13a27e6de44935b770449efc2486). */
const COMMIT = "bc88bd6305ac85f8832a03f42a58d0303408f847";

/** Their length and sha256, by their name (`executableName`). */
const FILES: Readonly<Record<string, Omit<Download, "url">>> = {
	"pi-speech-darwin-arm64": {
		size: 9_209_264,
		sha256: "d453dadc89a7c6375c1b405c705d358781326834559dc97739a69810ac5b316e",
	},
	"pi-speech-darwin-x64": {
		size: 10_507_824,
		sha256: "b557c1b594c70d5118ae0c2e654418f5b7b9765647a69426a68edd45c54e6dbb",
	},
	"pi-speech-linux-arm64": {
		size: 9_311_792,
		sha256: "89cb9861581cdfd8859e6331fb7aa9924e9b1069bb1d826093f0005a16087fe1",
	},
	"pi-speech-linux-x64": {
		size: 11_516_008,
		sha256: "fc5163a2988e748c1f2409b8748d4c4e334cfbbcbe89bcf8b0206147a4096cec",
	},
	"pi-speech-windows-arm64.exe": {
		size: 10_079_232,
		sha256: "ac17c1f1f05954bb5a727ead1d73632a8ec4a1662f1e6ea7c05ffcd238103005",
	},
	"pi-speech-windows-x64.exe": {
		size: 12_268_544,
		sha256: "a7284df726e019bfae5a5dcfe5dc00a2d37c404d3a4b25e5eb0c63c7d10f88b1",
	},
};

/** Where file `name` is fetched and what it must be; none for a system there is no file for. */
export function downloadOf(name: string): Download | undefined {
	const file = Object.hasOwn(FILES, name) ? FILES[name] : undefined;
	return file && { url: `https://raw.githubusercontent.com/duylvh/pi-roam-voice/${COMMIT}/bin/${name}`, ...file };
}
