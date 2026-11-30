/** @type {import('tailwindcss').Config} */
const token = (name) => `rgb(var(--${name}) / <alpha-value>)`;

module.exports = {
	content: ['./src/pages/**/*.{js,ts,jsx,tsx}', './src/components/**/*.{js,ts,jsx,tsx}'],
	theme: {
		extend: {
			colors: {
				bg: token('bg'),
				surface: token('surface'),
				line: token('line'),
				fg: token('fg'),
				muted: token('muted'),
				accent: token('accent'),
			},
			fontFamily: {
				sans: ['Geist', 'Inter', 'system-ui', '-apple-system', 'sans-serif'],
				mono: ['Geist Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
			},
			letterSpacing: {
				tightest: '-0.045em',
			},
			typography: () => ({
				DEFAULT: {
					css: {
						'--tw-prose-body': 'rgb(var(--fg) / 0.8)',
						'--tw-prose-headings': 'rgb(var(--fg))',
						'--tw-prose-lead': 'rgb(var(--muted))',
						'--tw-prose-links': 'rgb(var(--fg))',
						'--tw-prose-bold': 'rgb(var(--fg))',
						'--tw-prose-counters': 'rgb(var(--muted))',
						'--tw-prose-bullets': 'rgb(var(--muted) / 0.6)',
						'--tw-prose-hr': 'rgb(var(--line))',
						'--tw-prose-quotes': 'rgb(var(--fg))',
						'--tw-prose-quote-borders': 'rgb(var(--line))',
						'--tw-prose-captions': 'rgb(var(--muted))',
						'--tw-prose-code': 'rgb(var(--fg))',
						'--tw-prose-pre-code': '#e6e6e9',
						'--tw-prose-pre-bg': '#101012',
						'--tw-prose-th-borders': 'rgb(var(--line))',
						'--tw-prose-td-borders': 'rgb(var(--line))',
						maxWidth: 'none',
						lineHeight: '1.75',
						'h2, h3, h4': {
							fontWeight: '600',
							letterSpacing: '-0.02em',
						},
						a: {
							fontWeight: '500',
							textDecorationColor: 'rgb(var(--muted) / 0.6)',
							textUnderlineOffset: '3px',
							'&:hover': {
								textDecorationColor: 'rgb(var(--fg))',
							},
						},
						'code::before': { content: 'none' },
						'code::after': { content: 'none' },
						':not(pre) > code': {
							fontWeight: '500',
							fontSize: '0.875em',
							backgroundColor: 'rgb(var(--surface))',
							border: '1px solid rgb(var(--line))',
							borderRadius: '0.3rem',
							padding: '0.1rem 0.35rem',
						},
					},
				},
			}),
		},
	},
	plugins: [require('@tailwindcss/typography')],
};
