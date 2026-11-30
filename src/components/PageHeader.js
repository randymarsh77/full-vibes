import DecodeText from './DecodeText';

export default function PageHeader({ eyebrow, title, lead }) {
	return (
		<header className="pb-12 pt-16 sm:pb-16 sm:pt-24">
			{eyebrow && <p className="eyebrow">{eyebrow}</p>}
			<h1 className="mt-4 text-4xl font-semibold tracking-tightest sm:text-5xl">
				<DecodeText text={title} speed={40} cursor />
			</h1>
			{lead && <p className="mt-5 max-w-xl text-lg leading-relaxed text-muted">{lead}</p>}
		</header>
	);
}
