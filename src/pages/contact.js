import Layout from '../components/Layout';
import PageHeader from '../components/PageHeader';
import { Arrow } from '../components/ProductList';
import { CONTACT_EMAIL } from '../lib/site';

export default function Contact() {
	return (
		<Layout title="Contact" description="Get in touch with Full Vibes.">
			<PageHeader eyebrow="Contact" title="Get in touch" />
			<div className="border-t border-line pt-10">
				<a
					href={`mailto:${CONTACT_EMAIL}`}
					className="group inline-block text-2xl font-semibold tracking-tight sm:text-3xl"
				>
					<span className="link">Contact for more information</span>{' '}
					<Arrow className="ml-1 inline-block h-5 w-5 text-muted transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-fg" />
				</a>
				<p className="mt-4 font-mono text-sm text-muted">{CONTACT_EMAIL}</p>
			</div>
		</Layout>
	);
}
