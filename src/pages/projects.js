import Layout from '../components/Layout';
import PageHeader from '../components/PageHeader';
import ProductList from '../components/ProductList';
import { products } from '../lib/site';

export default function Projects() {
	return (
		<Layout
			title="Products"
			description="Products from Full Vibes: frothy, Create Legend, My Compute Cloud, wreck-it, Playbeta and FoilSim."
		>
			<PageHeader
				eyebrow="Work"
				title="Products"
				lead="Weather forecasting, developer infrastructure, games and simulation, designed and built in-house."
			/>
			<ProductList products={products} detailed />
		</Layout>
	);
}
