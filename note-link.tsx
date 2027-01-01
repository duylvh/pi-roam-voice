// A link within a note of the Settings, as small as the note's text.

import { Link } from "@earendil-works/elanor-react";

export function NoteLink({ href, children }: { readonly href: string; readonly children: string }) {
	return (
		<Link href={href} rel="noopener noreferrer" style={{ fontSize: "inherit" }} target="_blank">
			{children}
		</Link>
	);
}
