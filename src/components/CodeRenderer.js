// Post HTML is rendered and syntax-highlighted at build time (see lib/posts.js).
export default function CodeRenderer({ html }) {
	return <div dangerouslySetInnerHTML={{ __html: html }} className="prose" />;
}
