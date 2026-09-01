<script lang="ts">
	let { data } = $props();
</script>

<svelte:head>
	<title>{data.title} · IRON Lab</title>
	<meta name="description" content={data.summary} />
</svelte:head>

<main id="main">
	<p class="kicker">{data.kicker}</p>
	<h1>{data.title}</h1>
	<p class="lede">{data.summary}</p>
	{#if data.headings.length}
		<nav aria-label="On this page">
			<ul class="toc">
				{#each data.headings as h}
					<li class={h.level === 3 ? 'l3' : ''}>
						<a href="#{h.id}">{h.text}</a>
					</li>
				{/each}
			</ul>
		</nav>
	{/if}
	<div class="md">{@html data.html}</div>
</main>
