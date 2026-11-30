import Link from 'next/link';
import { getAllPostIds, getPostData } from '../../lib/posts';
import Layout from '../../components/Layout';
import CodeRenderer from '../../components/CodeRenderer';
import { formatDate } from '../../components/PostList';

export default function Post({ postData }) {
	return (
		<Layout title={postData.title} description={postData.excerpt}>
			<article className="mx-auto max-w-[44rem] pt-14 sm:pt-20">
				<Link href="/blog" className="text-sm text-muted transition-colors hover:text-fg">
					← Blog
				</Link>

				<header className="mt-10 border-b border-line pb-10">
					<p className="font-mono text-xs text-muted">
						<time dateTime={postData.date}>{formatDate(postData.date, 'MMMM d, yyyy')}</time>
						{postData.tags?.length > 0 && <span> · {postData.tags.join(' · ')}</span>}
					</p>
					<h1 className="mt-4 text-3xl font-semibold leading-tight tracking-tightest sm:text-[2.75rem] sm:leading-[1.1]">
						{postData.title}
					</h1>
					{postData.excerpt && (
						<p className="mt-5 text-lg leading-relaxed text-muted">{postData.excerpt}</p>
					)}
				</header>

				{postData.coverImage && (
					// eslint-disable-next-line @next/next/no-img-element
					<img
						src={postData.coverImage}
						alt=""
						className="mt-10 w-full rounded-xl border border-line"
					/>
				)}

				<div className="mt-10">
					<CodeRenderer html={postData.contentHtml} />
				</div>
			</article>
		</Layout>
	);
}

export async function getStaticPaths() {
	return {
		paths: getAllPostIds(),
		fallback: false,
	};
}

export async function getStaticProps({ params }) {
	const postData = await getPostData(params.id);
	return {
		props: {
			postData,
		},
	};
}
