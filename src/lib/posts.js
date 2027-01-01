import fs from 'fs';
import path from 'path';
import matter from 'gray-matter';
import { remark } from 'remark';
import html from 'remark-html';
import gfm from 'remark-gfm';
import Prism from 'prismjs';
import loadLanguages from 'prismjs/components/index';

loadLanguages.silent = true;

function escapeHtml(value) {
	return value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

const AUTHORS = ['llm', 'human'];

const postsDirectory = path.join(process.cwd(), 'posts');

function getPostFileNames() {
	if (!fs.existsSync(postsDirectory)) {
		return [];
	}
	return fs.readdirSync(postsDirectory).filter((fileName) => fileName.endsWith('.md'));
}

export function getSortedPostsData() {
	const fileNames = getPostFileNames();
	const allPostsData = fileNames.map((fileName) => {
		// Remove ".md" from file name to get id
		const id = fileName.replace(/\.md$/, '');

		// Read markdown file as string
		const fullPath = path.join(postsDirectory, fileName);
		const fileContents = fs.readFileSync(fullPath, 'utf8');

		// Use gray-matter to parse the post metadata section
		const matterResult = matter(fileContents);

		// The blog lists posts by author, so a post without one would silently go missing
		if (!AUTHORS.includes(matterResult.data.author)) {
			throw new Error(`posts/${fileName}: author must be one of ${AUTHORS.join(', ')}`);
		}

		// Combine the data with the id
		return {
			id,
			...matterResult.data,
		};
	});
	// Sort posts by date
	return allPostsData.sort((a, b) => {
		if (a.date < b.date) {
			return 1;
		} else {
			return -1;
		}
	});
}

export function getAllPostIds() {
	const fileNames = getPostFileNames();

	return fileNames.map((fileName) => {
		return {
			params: {
				id: fileName.replace(/\.md$/, ''),
			},
		};
	});
}

export async function getPostData(id) {
	const fullPath = path.join(postsDirectory, `${id}.md`);
	const fileContents = fs.readFileSync(fullPath, 'utf8');

	// Use gray-matter to parse the post metadata section
	const matterResult = matter(fileContents);

	// Use remark to convert markdown into HTML string
	const processedContent = await remark()
		.use(gfm)
		.use(html, {
			sanitize: false, // Allow raw HTML for code blocks
			handlers: {
				// Highlight code blocks at build time so no Prism runs in the browser
				code(h, node) {
					const lang = node.lang ? node.lang.toLowerCase() : 'text';
					if (lang !== 'text' && !Prism.languages[lang]) {
						try {
							loadLanguages([lang]);
						} catch {
							// Unknown language: fall through to plain text
						}
					}
					const grammar = Prism.languages[lang];
					const value = node.value || '';
					const code = grammar ? Prism.highlight(value, grammar, lang) : escapeHtml(value);
					return {
						type: 'raw',
						value: `<pre class="language-${lang}"><code class="language-${lang}">${code}</code></pre>`,
					};
				},
			},
		})
		.process(matterResult.content);

	const contentHtml = processedContent.toString();

	// Combine the data with the id and contentHtml
	return {
		id,
		contentHtml,
		...matterResult.data,
	};
}
