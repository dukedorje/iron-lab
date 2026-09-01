import { allPages, homePage } from '$lib/content';

export function load() {
	const home = homePage();
	return {
		title: home.title,
		summary: home.summary,
		html: home.html,
		pages: allPages().map(({ slug, title, kicker, summary }) => ({
			slug,
			title,
			kicker,
			summary
		}))
	};
}
