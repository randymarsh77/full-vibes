export const SITE_NAME = 'Full Vibes';
export const SITE_URL = 'https://fullvibes.dev';
export const CONTACT_EMAIL = 'hello@fullvibes.dev';

// Products shown on the site. Order here is the order shown on the site.
export const products = [
	{
		name: 'frothy',
		domain: 'frothy.surf',
		url: 'https://frothy.surf',
		category: 'Weather',
		summary: 'High-resolution wind forecasts for the Pacific Northwest.',
		description:
			'Wind maps for Bellingham Bay, the San Juans and Pacific Northwest waters, run on our own WRF weather models with nested grids down to 222 m over water. Every forecast is scored in public against real stations, and the same tools are open for anyone to build, run and verify their own models.',
	},
	{
		name: 'Create Legend',
		domain: 'createlegend.gg',
		url: 'https://createlegend.gg',
		category: 'Games',
		summary: 'An AI-narrated tabletop adventure.',
		description:
			'A tabletop adventure run by an AI narrator, with art, narration and sound generated as the story unfolds.',
	},
	{
		name: 'My Compute Cloud',
		domain: 'mycompute.cloud',
		url: 'https://mycompute.cloud',
		category: 'Infrastructure',
		summary: 'Run cloud work on the machines you own.',
		description:
			'A control plane that hands cloud work — builds, tasks and agent sessions — to machines you already own. Each job runs in a clean, single-use virtual machine or directly on the host, with no inbound ports and pricing per host rather than per minute.',
	},
	{
		name: 'wreck-it',
		domain: 'wreckit.app',
		url: 'https://wreckit.app',
		category: 'Developer tools',
		summary: 'Autonomous AI agent orchestration for your codebase.',
		description:
			'Turns natural-language goals into structured task plans and works through them with a critic reviewing each step. Runs headless in GitHub Actions or interactively in a terminal UI, re-plans when tasks fail, and keeps an audit trail of every run.',
	},
	{
		name: 'Playbeta',
		domain: 'playbeta.gg',
		url: 'https://playbeta.gg',
		category: 'Games',
		summary: 'Souls-style combat, three ways to play.',
		description:
			'Explore a haunted gothic crypt, duel named bosses in their own arenas, or face other players in online PvP. Playable in the browser, with native clients for macOS, Windows and Linux.',
	},
	{
		name: 'FoilSim',
		domain: 'foilsim.com',
		url: 'https://foilsim.com',
		category: 'Simulation',
		summary: 'Ride a hydrofoil in the browser.',
		description:
			'A hydrofoil simulator for the browser. Ride with a pump board, handheld wing, kite, parawing, tow boat or electric motor, swap gear, change the wind and waves, then compare speed, ride height and distance across runs.',
	},
];

// Projects shown on /open-source. Same shape as products.
export const openSourceProjects = [
	{
		name: 'wkhtmltopdf',
		domain: 'github.com',
		url: 'https://github.com/randymarsh77/wkhtmltopdf',
		category: 'Rust',
		summary: 'wkhtmltopdf, rewritten in Rust.',
		description:
			'A Rust rewrite of the wkhtmltopdf and wkhtmltoimage command-line tools, which render HTML to PDF and images. It keeps the libwkhtmltox C interface for applications that link against the original, and can render with WebKit, Qt WebEngine or Chrome.',
	},
	{
		name: 'static-nix-cache',
		domain: 'github.com',
		url: 'https://github.com/randymarsh77/static-nix-cache',
		category: 'Nix',
		summary: 'A Nix binary cache on GitHub Releases and Pages.',
		description:
			'A Nix binary cache with no server to run. GitHub Actions upload build artifacts to GitHub Releases and publish the cache metadata to GitHub Pages. Private repositories can use a private Cloudflare R2 cache instead.',
	},
	{
		name: 'super-secret',
		domain: 'github.com',
		url: 'https://github.com/randymarsh77/super-secret',
		category: 'Secrets',
		summary: 'Import, push and rotate project secrets with 1Password.',
		description:
			'Imports, pushes and rotates a project’s secrets with 1Password as the store. One manifest per repository says which secrets exist, where each is used and how it is rotated. Every command is a dry run by default, and values never appear in output.',
	},
];
