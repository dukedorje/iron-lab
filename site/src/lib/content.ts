import { marked, type Tokens } from 'marked';
import { parse as parseYaml } from 'yaml';
import manifestRaw from '../../content/manifest.yaml?raw';

const files = import.meta.glob('../../content/*.md', {
	query: '?raw',
	eager: true,
	import: 'default'
}) as Record<string, string>;

export type Heading = { id: string; text: string; level: number };

export type Page = {
	slug: string;
	file: string;
	title: string;
	summary: string;
	kicker: string;
	html: string;
	headings: Heading[];
};

type Manifest = {
	home: string;
	pages: string[];
};

function basename(path: string): string {
	const name = path.split('/').pop() ?? path;
	return name;
}

function fileMap(): Map<string, string> {
	const m = new Map<string, string>();
	for (const [path, raw] of Object.entries(files)) {
		m.set(basename(path), raw);
	}
	return m;
}

function parseFrontmatter(raw: string): { meta: Record<string, string>; body: string } {
	if (!raw.startsWith('---')) return { meta: {}, body: raw };
	const end = raw.indexOf('\n---', 3);
	if (end < 0) return { meta: {}, body: raw };
	const yamlBlock = raw.slice(4, end);
	const body = raw.slice(end + 4).replace(/^\n/, '');
	const meta = (parseYaml(yamlBlock) ?? {}) as Record<string, string>;
	return { meta, body };
}

function slugify(text: string): string {
	return text
		.toLowerCase()
		.trim()
		.replace(/[`*_]/g, '')
		.replace(/[^\w\s-]/g, '')
		.replace(/\s+/g, '-');
}

function mdToHtml(body: string): { html: string; headings: Heading[] } {
	const headings: Heading[] = [];
	const renderer = new marked.Renderer();

	renderer.heading = ({ text, depth }: Tokens.Heading) => {
		const id = slugify(text);
		if (depth === 2 || depth === 3) headings.push({ id, text, level: depth });
		return `<h${depth} id="${id}"><a class="anchor" href="#${id}">${text}</a></h${depth}>`;
	};

	renderer.link = ({ href, title, text }: Tokens.Link) => {
		let url = href ?? '';
		if (url.endsWith('.md')) {
			const slug = url.replace(/^\.\//, '').replace(/\.md$/, '');
			url = `../${slug}/`;
		}
		const t = title ? ` title="${title}"` : '';
		const extra = /^https?:\/\//.test(url)
			? ' target="_blank" rel="noreferrer"'
			: '';
		return `<a href="${url}"${t}${extra}>${text}</a>`;
	};

	const html = marked.parse(body, { renderer, gfm: true, async: false }) as string;
	return { html, headings };
}

function loadFile(file: string): Page {
	const raw = fileMap().get(file);
	if (!raw) {
		throw new Error(`manifest lists ${file} but it is not in site/content/`);
	}
	const { meta, body } = parseFrontmatter(raw);
	const { html, headings } = mdToHtml(body);
	const slug = file.replace(/\.md$/, '');
	return {
		slug,
		file,
		title: String(meta.title ?? slug),
		summary: String(meta.summary ?? ''),
		kicker: String(meta.kicker ?? ''),
		html,
		headings
	};
}

function readManifest(): Manifest {
	const m = parseYaml(manifestRaw) as { home: string; pages: Array<string | { file: string }> };
	const pages = m.pages.map((p) => (typeof p === 'string' ? p : p.file));
	return { home: m.home, pages };
}

export function homePage(): Page {
	return loadFile(readManifest().home);
}

export function allPages(): Page[] {
	return readManifest().pages.map(loadFile);
}

export function pageBySlug(slug: string): Page | undefined {
	return allPages().find((p) => p.slug === slug);
}
