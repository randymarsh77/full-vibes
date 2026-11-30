import { useEffect, useRef } from 'react';

// Animated ASCII shader: a slow interference pattern rendered as characters,
// with a ripple that follows the pointer. Colours come from the theme tokens.
const RAMP = ' ..::-=+*#%@';
const CELL_W = 11;
const CELL_H = 18;
const FRAME_MS = 1000 / 24;

function readToken(name) {
	return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export default function AsciiField({ className = '' }) {
	const canvasRef = useRef(null);

	useEffect(() => {
		const canvas = canvasRef.current;
		const ctx = canvas.getContext('2d');
		const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
		const darkScheme = window.matchMedia('(prefers-color-scheme: dark)');

		let width = 0;
		let height = 0;
		let cols = 0;
		let rows = 0;
		let fg = '';
		let accent = '';
		let frame = 0;
		let last = 0;
		let visible = true;
		const pointer = { x: -9999, y: -9999, active: false };

		const readColours = () => {
			fg = readToken('--fg');
			accent = readToken('--accent');
		};

		const resize = () => {
			const rect = canvas.getBoundingClientRect();
			const dpr = Math.min(window.devicePixelRatio || 1, 2);
			width = rect.width;
			height = rect.height;
			canvas.width = Math.round(width * dpr);
			canvas.height = Math.round(height * dpr);
			ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
			cols = Math.ceil(width / CELL_W);
			rows = Math.ceil(height / CELL_H);
			draw(performance.now());
		};

		const draw = (now) => {
			const t = now / 1000;
			ctx.clearRect(0, 0, width, height);
			ctx.font = `13px "Geist Mono", ui-monospace, Menlo, monospace`;
			ctx.textBaseline = 'top';

			for (let row = 0; row < rows; row++) {
				for (let col = 0; col < cols; col++) {
					const x = col * CELL_W;
					const y = row * CELL_H;
					const u = col / 14;
					const v = row / 7;

					let value =
						Math.sin(u + t * 0.45) +
						Math.sin(v * 1.3 - t * 0.3) +
						Math.sin((u + v) * 0.7 + t * 0.2) +
						Math.sin(Math.hypot(u - 4, v - 2) - t * 0.6);
					value = (value + 4) / 8;
					value = Math.min(1, Math.max(0, (value - 0.5) * 2.1 + 0.5));

					let glow = 0;
					if (pointer.active) {
						const distance = Math.hypot(x - pointer.x, y - pointer.y);
						if (distance < 220) {
							glow = (1 - distance / 220) * (0.6 + 0.4 * Math.sin(distance / 14 - t * 5));
							value = Math.min(1, value + glow * 0.45);
						}
					}

					const index = Math.floor(value * (RAMP.length - 1));
					const char = RAMP[index];
					if (char === ' ') continue;

					const hot = value > 0.8 || glow > 0.5;
					ctx.fillStyle = hot
						? `rgb(${accent} / ${0.6 + value * 0.4})`
						: `rgb(${fg} / ${0.14 + value * 0.5})`;
					ctx.fillText(char, x, y);
				}
			}
		};

		const loop = (now) => {
			frame = requestAnimationFrame(loop);
			if (!visible || now - last < FRAME_MS) return;
			last = now;
			draw(now);
		};

		const start = () => {
			cancelAnimationFrame(frame);
			if (reducedMotion.matches) {
				draw(0);
			} else {
				frame = requestAnimationFrame(loop);
			}
		};

		const onPointerMove = (event) => {
			const rect = canvas.getBoundingClientRect();
			pointer.x = event.clientX - rect.left;
			pointer.y = event.clientY - rect.top;
			pointer.active = pointer.y > -100 && pointer.y < rect.height + 100;
		};
		const onThemeChange = () => {
			readColours();
			draw(performance.now());
		};

		const resizeObserver = new ResizeObserver(resize);
		const intersectionObserver = new IntersectionObserver(([entry]) => {
			visible = entry.isIntersecting;
		});

		readColours();
		resizeObserver.observe(canvas);
		intersectionObserver.observe(canvas);
		window.addEventListener('pointermove', onPointerMove, { passive: true });
		darkScheme.addEventListener('change', onThemeChange);
		reducedMotion.addEventListener('change', start);
		document.fonts?.ready.then(() => draw(performance.now()));
		start();

		return () => {
			cancelAnimationFrame(frame);
			resizeObserver.disconnect();
			intersectionObserver.disconnect();
			window.removeEventListener('pointermove', onPointerMove);
			darkScheme.removeEventListener('change', onThemeChange);
			reducedMotion.removeEventListener('change', start);
		};
	}, []);

	return <canvas ref={canvasRef} aria-hidden="true" className={className} />;
}
