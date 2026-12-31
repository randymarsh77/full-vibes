import Layout from '../components/Layout';
import PageHeader from '../components/PageHeader';
import PostList from '../components/PostList';
import { getSortedPostsData } from '../lib/posts';

const SECTIONS = [
	{ author: 'llm', title: 'LLM' },
	{ author: 'human', title: 'Human' },
];

function PostSection({ title, posts }) {
	const years = [...new Set(posts.map((post) => post.date.slice(0, 4)))];

	return (
		<section className="mb-20 last:mb-0">
			<h2 className="mb-8 text-2xl font-semibold tracking-tight sm:text-3xl">{title}</h2>

			{posts.length === 0 && (
				<p className="border-t border-line pt-6 text-muted">Nothing yet</p>
			)}

			{years.map((year) => (
				<div key={year} className="mb-14 last:mb-0">
					<h3 className="eyebrow mb-4">{year}</h3>
					<PostList posts={posts.filter((post) => post.date.startsWith(year))} heading="h4" />
				</div>
			))}
		</section>
	);
}

export default function Blog({ allPostsData }) {
	return (
		<Layout
			title="Blog"
			description="Notes from Full Vibes on features we ship, work in progress, and new products and sites we launch."
		>
			<PageHeader
				eyebrow="Blog"
				title="Notes from the work"
				lead="Features we ship, problems we solve along the way, and new products and sites as they launch."
			/>

			{SECTIONS.map(({ author, title }) => (
				<PostSection
					key={author}
					title={title}
					posts={allPostsData.filter((post) => post.author === author)}
				/>
			))}
		</Layout>
	);
}

export async function getStaticProps() {
	return {
		props: {
			allPostsData: getSortedPostsData(),
		},
	};
}
