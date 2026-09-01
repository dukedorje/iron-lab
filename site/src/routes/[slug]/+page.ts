import { error } from '@sveltejs/kit';
import { allPages, pageBySlug } from '$lib/content';

export function entries() {
	return allPages().map((p) => ({ slug: p.slug }));
}

export function load({ params }) {
	const page = pageBySlug(params.slug);
	if (!page) error(404, 'Not an IRON Lab aspect');
	return page;
}
