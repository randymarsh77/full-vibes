import Link from 'next/link';
import Layout from '../components/Layout';
import ProductList, { Arrow } from '../components/ProductList';
import PostList from '../components/PostList';
import AsciiField from '../components/AsciiField';
import DecodeText from '../components/DecodeText';
import RotatingWord from '../components/RotatingWord';
import { getSortedPostsData } from '../lib/posts';
import { CONTACT_EMAIL, products } from '../lib/site';

function SectionHeading({ eyebrow, title, href, linkLabel }) {
	return (
		<div className="mb-8 flex items-end justify-between gap-6">
			<div>
				<p className="eyebrow">{eyebrow}</p>
				<h2 className="mt-3 text-2xl font-semibold tracking-tight sm:text-3xl">{title}</h2>
			</div>
			{href && (
				<Link
					href={href}
					className="hidden shrink-0 text-sm text-muted transition-colors hover:text-fg sm:block"
				>
					{linkLabel} →
				</Link>
			)}
		</div>
	);
}

const HEADLINE = ['A studio for ', ' software.'];
const HEADLINE_WORDS = ['ambitious', 'inventive', 'rigorous', 'playful', 'unusual'];
const DECODE_SPEED = 28;

function Hero() {
	return (
		<section className="relative isolate overflow-hidden border-b border-line/70">
			<AsciiField className="hero-field absolute inset-0 -z-10 h-full w-full opacity-40 sm:opacity-100" />
			<div aria-hidden="true" className="scanlines absolute inset-0 -z-10" />
			<div className="container-page pb-24 pt-24 sm:pb-36 sm:pt-36">
				<p className="eyebrow">Software studio</p>
				<h1 className="mt-6 max-w-3xl text-[2.6rem] font-semibold leading-[1.05] tracking-tightest sm:text-6xl md:text-7xl">
					<span className="sr-only">{HEADLINE.join(HEADLINE_WORDS[0])}</span>
					<span aria-hidden="true">
						<DecodeText text={HEADLINE[0]} speed={DECODE_SPEED} announce={false} />
						<RotatingWord
							words={HEADLINE_WORDS}
							decodeDelay={HEADLINE[0].length * DECODE_SPEED}
							decodeSpeed={DECODE_SPEED}
						/>
						<DecodeText
							text={HEADLINE[1]}
							speed={DECODE_SPEED}
							delay={(HEADLINE[0].length + HEADLINE_WORDS[0].length) * DECODE_SPEED}
							announce={false}
							cursor
						/>
					</span>
				</h1>
				<p className="mt-7 max-w-xl text-lg leading-relaxed text-muted">
					Full Vibes designs and builds software. Contracts available upon request.
				</p>
				<div className="mt-10 flex flex-wrap gap-3">
					<Link href="/projects" className="btn-primary">
						View products
					</Link>
					<Link href="/blog" className="btn-secondary bg-bg/60 backdrop-blur-sm">
						Read the blog
					</Link>
				</div>
			</div>
		</section>
	);
}

export default function Home({ latestPosts }) {
	return (
		<Layout
			hero={<Hero />}
			description="Full Vibes designs and builds software. Contracts available upon request."
		>
			<section className="pb-20 pt-20 sm:pb-28 sm:pt-24">
				<SectionHeading
					eyebrow="Work"
					title="Products"
					href="/projects"
					linkLabel="All products"
				/>
				<ProductList products={products} />
			</section>

			{latestPosts.length > 0 && (
				<section className="pb-20 sm:pb-28">
					<SectionHeading eyebrow="Blog" title="Latest writing" href="/blog" linkLabel="All posts" />
					<PostList posts={latestPosts} />
				</section>
			)}

			<section className="rounded-2xl border border-line bg-surface px-6 py-12 sm:px-12 sm:py-16">
				<p className="eyebrow">Contact</p>
				<a
					href={`mailto:${CONTACT_EMAIL}`}
					className="group mt-4 inline-block text-2xl font-semibold tracking-tight sm:text-4xl"
				>
					<span className="link">Contact for more information</span>{' '}
					<Arrow className="ml-1 inline-block h-5 w-5 text-muted transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-fg sm:h-6 sm:w-6" />
				</a>
			</section>
		</Layout>
	);
}

export async function getStaticProps() {
	return {
		props: {
			latestPosts: getSortedPostsData().slice(0, 3),
		},
	};
}
