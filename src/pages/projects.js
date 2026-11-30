import Layout from '../components/Layout';
import PageHeader from '../components/PageHeader';
import ProductList from '../components/ProductList';

export default function Projects() {
	return (
		<Layout
			title="Products"
			description="Products from Full Vibes: frothy, Create Legend, My Compute Cloud, wreck-it and Playbeta."
		>
			<PageHeader
				eyebrow="Work"
				title="Products"
				lead="Weather forecasting, developer infrastructure and games, designed and built in-house."
			/>
			<ProductList detailed />
		</Layout>
	);
}
