import Layout from '../components/Layout';
import PageHeader from '../components/PageHeader';
import ProductList from '../components/ProductList';
import { openSourceProjects } from '../lib/site';

export default function OpenSource() {
	return (
		<Layout
			title="Open source"
			description="Open source projects from Full Vibes: wkhtmltopdf in Rust, static-nix-cache and super-secret."
		>
			<PageHeader
				eyebrow="Code"
				title="Open source"
				lead="Tools we build and maintain in the open."
			/>
			<ProductList products={openSourceProjects} detailed />
		</Layout>
	);
}
