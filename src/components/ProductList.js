import { products } from '../lib/site';
import { useScramble } from './DecodeText';

export function Arrow({ className = '' }) {
	return (
		<svg
			aria-hidden="true"
			viewBox="0 0 16 16"
			fill="none"
			stroke="currentColor"
			strokeWidth="1.5"
			strokeLinecap="round"
			strokeLinejoin="round"
			className={`h-3.5 w-3.5 ${className}`}
		>
			<path d="M4.5 11.5l7-7M5.5 4.5h6v6" />
		</svg>
	);
}

function ProductRow({ product, index, detailed }) {
	const [domain, scramble] = useScramble(product.domain);

	return (
				<li className="border-b border-line">
					<a
						href={product.url}
						target="_blank"
						rel="noopener noreferrer"
						onMouseEnter={scramble}
						onFocus={scramble}
						className="group relative grid gap-x-8 gap-y-3 py-7 transition-colors sm:grid-cols-[3rem_minmax(0,14rem)_1fr] sm:py-8"
					>
						<span
							aria-hidden="true"
							className="absolute inset-y-0 -left-4 w-px origin-top scale-y-0 bg-accent transition-transform duration-300 group-hover:scale-y-100"
						/>
						<span className="hidden pt-1 font-mono text-xs text-muted transition-colors group-hover:text-accent sm:block">
							<span className="group-hover:hidden">{String(index + 1).padStart(2, '0')}</span>
							<span className="hidden group-hover:inline">&gt;_</span>
						</span>
						<div>
							<h3 className="text-xl font-semibold tracking-tight">{product.name}</h3>
							<p className="mt-1.5 inline-flex items-center gap-1.5 font-mono text-[13px] text-muted transition-colors group-hover:text-accent">
								<span aria-hidden="true">{domain}</span>
								<span className="sr-only">{product.domain}</span>
								<Arrow className="transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5" />
							</p>
						</div>
						<div>
							<p className="text-[15px] leading-relaxed text-fg/80">
								{detailed ? product.description : product.summary}
							</p>
							<p className="mt-3 text-xs text-muted">{product.category}</p>
						</div>
					</a>
				</li>
	);
}

export default function ProductList({ detailed = false }) {
	return (
		<ul className="border-t border-line">
			{products.map((product, index) => (
				<ProductRow key={product.domain} product={product} index={index} detailed={detailed} />
			))}
		</ul>
	);
}
