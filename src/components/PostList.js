import Link from 'next/link';
import { format, parseISO } from 'date-fns';

export function formatDate(date, pattern = 'MMM d, yyyy') {
	return format(parseISO(date), pattern);
}

export default function PostList({ posts, heading: Heading = 'h3' }) {
	return (
		<ul className="border-t border-line">
			{posts.map((post) => (
				<li key={post.id} className="border-b border-line">
					<Link
						href={`/posts/${post.id}`}
						className="group grid gap-x-8 gap-y-2 py-6 sm:grid-cols-[8rem_1fr]"
					>
						<time dateTime={post.date} className="pt-1 font-mono text-xs text-muted">
							{formatDate(post.date)}
						</time>
						<div>
							<Heading className="text-lg font-semibold tracking-tight transition-colors group-hover:text-accent">
								{post.title}
							</Heading>
							{post.excerpt && (
								<p className="mt-1.5 text-[15px] leading-relaxed text-muted">{post.excerpt}</p>
							)}
							{post.tags?.length > 0 && (
								<p className="mt-3 text-xs text-muted">{post.tags.join(' · ')}</p>
							)}
						</div>
					</Link>
				</li>
			))}
		</ul>
	);
}
