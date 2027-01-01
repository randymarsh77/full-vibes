import Link from 'next/link';
import Head from 'next/head';
import { useRouter } from 'next/router';
import { SITE_NAME, CONTACT_EMAIL } from '../lib/site';

const NAV = [
	{ href: '/projects', label: 'Products' },
	{ href: '/open-source', label: 'Open source' },
	{ href: '/blog', label: 'Blog', match: ['/blog', '/posts'] },
	{ href: '/contact', label: 'Contact' },
];

function Wordmark() {
	return (
		<Link href="/" className="flex items-center gap-2.5 text-[15px] font-semibold tracking-tight">
			<span aria-hidden="true" className="grid h-5 w-5 place-items-center rounded-[5px] bg-fg">
				<span className="h-1.5 w-1.5 rounded-full bg-bg" />
			</span>
			<span className="sr-only sm:not-sr-only">{SITE_NAME}</span>
		</Link>
	);
}

export default function Layout({ children, title, description, hero }) {
	const { pathname } = useRouter();
	const isActive = ({ href, match }) =>
		(match || [href]).some((prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`));

	return (
		<div className="flex min-h-screen flex-col">
			<Head>
				<title>{title ? `${title} — ${SITE_NAME}` : SITE_NAME}</title>
				{description && <meta name="description" content={description} />}
			</Head>

			<header className="sticky top-0 z-20 border-b border-line/70 bg-bg/80 backdrop-blur-md">
				<div className="container-page flex h-14 items-center justify-between">
					<Wordmark />
					<nav aria-label="Main">
						<ul className="flex items-center gap-5 text-sm sm:gap-7">
							{NAV.map((item) => (
								<li key={item.href}>
									<Link
										href={item.href}
										aria-current={isActive(item) ? 'page' : undefined}
										className={`transition-colors hover:text-fg ${
											isActive(item) ? 'text-fg' : 'text-muted'
										}`}
									>
										{item.label}
									</Link>
								</li>
							))}
						</ul>
					</nav>
				</div>
			</header>

			{hero}

			<main className="container-page flex-1">{children}</main>

			<footer className="mt-24 border-t border-line/70">
				<div className="container-page flex flex-col gap-3 py-8 text-sm text-muted sm:flex-row sm:items-center sm:justify-between">
					<p>
						© {new Date().getFullYear()} {SITE_NAME}
					</p>
					<a href={`mailto:${CONTACT_EMAIL}`} className="transition-colors hover:text-fg">
						{CONTACT_EMAIL}
					</a>
				</div>
			</footer>
		</div>
	);
}
