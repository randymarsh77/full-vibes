import { useEffect, useRef, useState } from 'react';
import DecodeText from './DecodeText';

// Swaps one word for the next: the current word breaks into pixel blocks that
// crumble and fall away, while the next word's blocks drop in from above and
// stack into place. Blocks are sampled from the real glyphs, so they line up
// with the DOM text they replace.

const GRAVITY = 2600; // px/s², for the outgoing blocks
const IN_START = 260; // ms before the incoming word starts to fall
const IN_FALL = 520; // ms each incoming block takes to land
const STAGGER = 300; // max per-block start delay
const HOLD = 90; // ms the finished blocks rest before the text takes over
const TOTAL = IN_START + STAGGER + IN_FALL + HOLD;

function sampleBlocks(word, { font, letterSpacing, width, height, baseline, block }) {
	const canvas = document.createElement('canvas');
	canvas.width = Math.ceil(width) + block;
	canvas.height = Math.ceil(height);
	const ctx = canvas.getContext('2d', { willReadFrequently: true });
	ctx.font = font;
	if ('letterSpacing' in ctx) ctx.letterSpacing = letterSpacing;
	ctx.textBaseline = 'alphabetic';
	ctx.fillText(word, 0, baseline);

	const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
	const rows = Math.ceil(canvas.height / block);
	const blocks = [];
	for (let row = 0; row < rows; row++) {
		for (let x = 0; x < canvas.width; x += block) {
			const sx = Math.min(canvas.width - 1, x + (block >> 1));
			const sy = Math.min(canvas.height - 1, row * block + (block >> 1));
			if (data[(sy * canvas.width + sx) * 4 + 3] < 110) continue;
			// Lower rows move first, so the word crumbles from (and stacks from) the bottom
			const fromBottom = 1 - row / rows;
			blocks.push({
				x,
				y: row * block,
				delay: Math.random() * STAGGER * 0.55 + fromBottom * STAGGER * 0.45,
				stackDelay: Math.random() * STAGGER * 0.5 + fromBottom * STAGGER * 0.5,
				vx: (Math.random() - 0.5) * 50,
				vy: -Math.random() * 90,
			});
		}
	}
	return blocks;
}

export default function RotatingWord({ words, interval = 3000, decodeDelay = 0, decodeSpeed = 28 }) {
	const [index, setIndex] = useState(0);
	const [rotated, setRotated] = useState(false);
	const rootRef = useRef(null);
	const textRef = useRef(null);
	const probeRef = useRef(null);
	const measureRef = useRef(null);
	const canvasRef = useRef(null);

	useEffect(() => {
		if (words.length < 2) return undefined;
		const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
		const root = rootRef.current;
		const text = textRef.current;
		const canvas = canvasRef.current;
		const ctx = canvas.getContext('2d');

		let current = 0;
		let timer = 0;
		let frame = 0;
		let failsafe = 0;

		const schedule = (delay = interval) => {
			timer = setTimeout(step, delay);
		};

		const finish = (onDone) => {
			cancelAnimationFrame(frame);
			clearTimeout(failsafe);
			ctx.clearRect(0, 0, canvas.width, canvas.height);
			canvas.style.display = 'none';
			text.style.color = '';
			root.style.width = '';
			onDone();
		};

		const transition = (from, to, onDone) => {
			const style = getComputedStyle(root);
			const fontSize = parseFloat(style.fontSize);
			const rect = root.getBoundingClientRect();
			const baseline = probeRef.current.getBoundingClientRect().top - rect.top;
			measureRef.current.textContent = to;
			const toWidth = measureRef.current.getBoundingClientRect().width;
			const fromWidth = rect.width;

			const block = Math.max(3, Math.round(fontSize / 14));
			const metrics = {
				font: `${style.fontWeight} ${fontSize}px ${style.fontFamily}`,
				letterSpacing: style.letterSpacing,
				height: rect.height,
				baseline,
				block,
			};
			const outgoing = sampleBlocks(from, { ...metrics, width: fromWidth });
			const incoming = sampleBlocks(to, { ...metrics, width: toWidth });

			const tokens = getComputedStyle(document.documentElement);
			const fg = tokens.getPropertyValue('--fg').trim();
			const accent = tokens.getPropertyValue('--accent').trim();

			// Canvas overlays the word, with room above for the drop and below for the fall
			const pad = Math.round(fontSize * 1.25);
			const drop = pad * 0.6;
			const cssWidth = Math.ceil(Math.max(fromWidth, toWidth)) + block * 4;
			const cssHeight = Math.ceil(rect.height) + pad * 2;
			const dpr = Math.min(window.devicePixelRatio || 1, 2);
			canvas.width = cssWidth * dpr;
			canvas.height = cssHeight * dpr;
			canvas.style.width = `${cssWidth}px`;
			canvas.style.height = `${cssHeight}px`;
			canvas.style.top = `${-pad}px`;
			canvas.style.display = 'block';
			ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

			const snap = (value) => Math.round(value / block) * block;

			const draw = (t) => {
				ctx.clearRect(0, 0, cssWidth, cssHeight);

				for (const p of outgoing) {
					const lt = (t - p.delay) / 1000;
					let x = p.x;
					let y = p.y;
					let alpha = 1;
					if (lt > 0) {
						const fall = p.vy * lt + 0.5 * GRAVITY * lt * lt;
						x += p.vx * lt;
						y += fall;
						alpha = 1 - Math.max(0, fall) / (pad * 0.95);
						if (alpha <= 0) continue;
					}
					ctx.fillStyle = `rgb(${fg} / ${alpha})`;
					ctx.fillRect(snap(x), snap(y) + pad, block, block);
				}

				for (const p of incoming) {
					const lt = t - IN_START - p.stackDelay;
					if (lt <= 0) continue;
					const k = Math.min(1, lt / IN_FALL);
					const y = p.y - drop * (1 - k * k);
					ctx.fillStyle =
						k < 1 ? `rgb(${accent} / ${Math.min(1, k * 2.5)})` : `rgb(${fg} / 1)`;
					ctx.fillRect(p.x, snap(y) + pad, block, block);
				}
			};

			// Hand over from DOM text to blocks in the same frame
			text.style.color = 'transparent';
			draw(0);
			root.style.width = `${fromWidth}px`;
			root.getBoundingClientRect(); // commit the starting width so the change transitions
			root.style.width = `${toWidth}px`;
			setRotated(true);
			setIndex(words.indexOf(to));

			const start = performance.now();
			const tick = (now) => {
				const t = now - start;
				if (t >= TOTAL) {
					finish(onDone);
					return;
				}
				draw(t);
				frame = requestAnimationFrame(tick);
			};
			frame = requestAnimationFrame(tick);
			// If frames stop arriving (tab hidden mid-flight), never leave the word blank
			failsafe = setTimeout(() => finish(onDone), TOTAL + 400);
		};

		function step() {
			const rect = root.getBoundingClientRect();
			const offscreen = rect.bottom < 0 || rect.top > window.innerHeight;
			if (reducedMotion.matches || document.hidden || offscreen) {
				schedule();
				return;
			}
			const next = (current + 1) % words.length;
			transition(words[current], words[next], () => {
				current = next;
				schedule();
			});
		}

		schedule(interval + decodeDelay);

		return () => {
			clearTimeout(timer);
			clearTimeout(failsafe);
			cancelAnimationFrame(frame);
			canvas.style.display = 'none';
			text.style.color = '';
			root.style.width = '';
		};
	}, [words, interval, decodeDelay]);

	return (
		<span ref={rootRef} className="rotating-word">
			<span ref={probeRef} className="rotating-word-probe" />
			<span ref={textRef}>
				{rotated ? (
					words[index]
				) : (
					<DecodeText text={words[0]} delay={decodeDelay} speed={decodeSpeed} announce={false} />
				)}
			</span>
			<span ref={measureRef} className="rotating-word-measure" />
			<canvas ref={canvasRef} className="rotating-word-canvas" />
		</span>
	);
}
