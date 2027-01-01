// The microphone, dictation's and the waveform, drawn here (a plugin gets none from Pi Roam's icon set): the microphone plain and struck through, in the text's colour, sized as
// the kit's icons (1.25em).

/** A microphone. */
export function MicIcon() {
	return <Mic muted={false} />;
}

/** A microphone struck through: muted. */
export function MicOffIcon() {
	return <Mic muted />;
}

/** A microphone and lines of text: dictation. */
export function DictateIcon() {
	return (
		<svg
			aria-hidden="true"
			fill="none"
			height="1.25em"
			stroke="currentColor"
			strokeLinecap="round"
			strokeWidth="2"
			viewBox="0 0 24 24"
			width="1.25em"
		>
			<rect height="10" rx="2.5" width="5" x="4.5" y="3" />
			<path d="M1.5 11a5.5 5.5 0 0 0 11 0M7 16.5v4.5M15 5h7.5M16.5 10.5h6M15 16h5" />
		</svg>
	);
}

/** A waveform: talking with each other. */
export function WaveIcon() {
	return (
		<svg
			aria-hidden="true"
			fill="none"
			height="1.25em"
			stroke="currentColor"
			strokeLinecap="round"
			strokeWidth="2"
			viewBox="0 0 24 24"
			width="1.25em"
		>
			<path d="M4 10.5v3M8 7.5v9M12 4v16M16 7.5v9M20 10.5v3" />
		</svg>
	);
}

function Mic({ muted }: { readonly muted: boolean }) {
	return (
		<svg
			aria-hidden="true"
			fill="none"
			height="1.25em"
			stroke="currentColor"
			strokeWidth="2"
			viewBox="0 0 24 24"
			width="1.25em"
		>
			<rect height="11" rx="3" width="6" x="9" y="3" />
			<path d="M5 11a7 7 0 0 0 14 0M12 18v3" strokeLinecap="round" />
			{muted ? <path d="M4 3l16 18" strokeLinecap="round" /> : null}
		</svg>
	);
}

/** Play; while it plays, stop. */
export function PlayIcon({ playing }: { readonly playing: boolean }) {
	return (
		<svg aria-hidden="true" fill="currentColor" height="1.25em" viewBox="0 0 24 24" width="1.25em">
			{playing ? <rect height="12" rx="1.5" width="12" x="6" y="6" /> : <path d="M8 5.5v13l10.5-6.5z" />}
		</svg>
	);
}
