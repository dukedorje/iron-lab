<script lang="ts">
	import '../app.css';
	import { page } from '$app/state';
	import { resolve } from '$app/paths';
	import ArrayMark from '$lib/ArrayMark.svelte';

	let { children, data } = $props();

	const onPage = $derived(page.params.slug);
</script>

<svelte:head>
	<title>IRON Lab</title>
	<meta
		name="description"
		content="Develop, load, and occupy AMD AI Engine programs on Ryzen AI NPUs."
	/>
</svelte:head>

<a class="skip" href="#main">Skip to content</a>

<div class="shell">
	<header class="mast">
		<a class="brand" href={resolve('/')}>
			<ArrayMark />
			<span>
				IRON Lab
				<small>WorldTreeNetwork</small>
			</span>
		</a>
		<nav class="mast-links" aria-label="External">
			<a href="https://github.com/WorldTreeNetwork/iron-lab">GitHub</a>
			<a href="https://github.com/WorldTreeNetwork/iron-lab/blob/main/LICENSE-MIT">MIT</a>
			<a href="https://github.com/WorldTreeNetwork/iron-lab/blob/main/LICENSE-APACHE">Apache-2.0</a>
		</nav>
	</header>

	<div class="body">
		<nav class="rail" aria-label="Aspects">
			<details open>
				<summary>Aspects</summary>
				<ul class="nav-list">
					{#each data.pages as p}
						<li>
							<a
								href={resolve(`/${p.slug}`)}
								aria-current={onPage === p.slug ? 'page' : undefined}
							>
								<span class="nav-kicker">{p.kicker}</span>
								<span class="nav-title">{p.title}</span>
							</a>
						</li>
					{/each}
				</ul>
			</details>
		</nav>
		{@render children()}
	</div>

	<footer class="foot">
		<span>Krackan / NPU6 first</span>
		<span>ironlab</span>
		<span>MIT OR Apache-2.0</span>
	</footer>
</div>
