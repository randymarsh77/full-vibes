import Layout from '../components/Layout';
import PageHeader from '../components/PageHeader';
import PostList from '../components/PostList';
import { getSortedPostsData } from '../lib/posts';

export default function Blog({ allPostsData }) {
	const years = [...new Set(allPostsData.map((post) => post.date.slice(0, 4)))];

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

			{allPostsData.length === 0 && (
				<p className="border-t border-line pt-10 text-muted">Nothing published yet.</p>
			)}

			{years.map((year) => (
				<section key={year} className="mb-14 last:mb-0">
					<h2 className="eyebrow mb-4">{year}</h2>
					<PostList posts={allPostsData.filter((post) => post.date.startsWith(year))} />
				</section>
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
