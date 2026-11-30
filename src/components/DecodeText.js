import { useCallback, useEffect, useRef, useState } from 'react';

const GLYPHS = '01<>/\\[]{}#$%&*+=-_';
const randomGlyph = () => GLYPHS[Math.floor(Math.random() * GLYPHS.length)];

const prefersReducedMotion = () =>
	typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/**
 * Scrambles a short string in place and resolves it left to right.
 * Returns the current display string and a function that replays the effect.
 * Intended for monospaced text, where the width does not change.
 */
export function useScramble(text, { duration = 450 } = {}) {
	const [display, setDisplay] = useState(text);
	const frame = useRef(0);

	const run = useCallback(() => {
		if (prefersReducedMotion()) return;
		cancelAnimationFrame(frame.current);
		const start = performance.now();
		const tick = (now) => {
			const progress = Math.min(1, (now - start) / duration);
			const resolved = Math.floor(progress * text.length);
			setDisplay(
				text
					.split('')
					.map((char, i) => (i < resolved || char === ' ' || char === '.' ? char : randomGlyph()))
					.join('')
			);
			if (progress < 1) frame.current = requestAnimationFrame(tick);
		};
		frame.current = requestAnimationFrame(tick);
	}, [text, duration]);

	useEffect(() => () => cancelAnimationFrame(frame.current), []);

	return [display, run];
}

/**
 * Reveals a heading left to right behind a short band of glyphs.
 *
 * The animation is pure CSS (see `.decode-char` in globals.css): it starts at
 * first paint without waiting for hydration, and the text can never be left
 * hidden by a stalled timer. Once it finishes, the per-character spans are
 * swapped for plain text so kerning is restored.
 */
export default function DecodeText({
	text,
	speed = 28,
	delay = 0,
	cursor = false,
	announce = true,
}) {
	const [done, setDone] = useState(false);
	const caret = cursor && <span aria-hidden="true" className="cursor-block" />;

	if (done) {
		return (
			<>
				{text}
				{caret}
			</>
		);
	}

	const chars = text.split('');
	const last = text.trimEnd().length - 1;

	return (
		<>
			{announce && <span className="sr-only">{text}</span>}
			<span aria-hidden={announce ? 'true' : undefined}>
				{chars.map((char, i) =>
					char === ' ' ? (
						' '
					) : (
						<span
							// eslint-disable-next-line react/no-array-index-key
							key={i}
							className="decode-char"
							data-glyph={GLYPHS[(i * 7 + char.charCodeAt(0)) % GLYPHS.length]}
							style={{ '--decode-delay': `${delay + i * speed}ms` }}
							onAnimationEnd={i === last ? () => setDone(true) : undefined}
						>
							{char}
						</span>
					)
				)}
			</span>
			{caret}
		</>
	);
}
