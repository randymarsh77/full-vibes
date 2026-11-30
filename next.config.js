/** @type {import('next').NextConfig} */
const nextConfig = {
	reactStrictMode: true,
	async redirects() {
		return [{ source: '/about', destination: '/', permanent: false }];
	},
	// Add environment variables that should be available on client-side
	// Don't add the API key here - it should only be available server-side
	env: {
		SITE_URL: process.env.SITE_URL || 'https://fullvibes.dev',
	},
};

module.exports = nextConfig;
