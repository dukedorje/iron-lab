<script lang="ts">
	import { resolve } from '$app/paths';

	let { data } = $props();
</script>

<svelte:head>
	<title>{data.title}</title>
	<meta name="description" content={data.summary} />
</svelte:head>

<main id="main">
	<p class="kicker">AMD AI Engine · Linux</p>
	<h1>{data.title}</h1>
	<p class="lede">{data.summary}</p>
	<div class="md">{@html data.html}</div>

	<section class="tiles" aria-label="Drill into an aspect">
		{#each data.pages as p}
			<a class="tile" href={resolve(`/${p.slug}`)}>
				<div class="kicker">{p.kicker}</div>
				<h2>{p.title}</h2>
				<p>{p.summary}</p>
			</a>
		{/each}
	</section>
</main>
