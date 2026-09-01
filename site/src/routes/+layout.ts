import { allPages } from '$lib/content';

export const prerender = true;
export const trailingSlash = 'always';

export function load() {
	return {
		pages: allPages().map(({ slug, title, kicker, summary }) => ({
			slug,
			title,
			kicker,
			summary
		}))
	};
}
