<svg class="mark" viewBox="0 0 52 40" aria-hidden="true" width="36" height="28">
	{#each Array.from({ length: 12 }, (_, i) => i) as i}
		{@const col = i % 4}
		{@const row = Math.floor(i / 4)}
		<rect
			x={col * 13 + 1}
			y={row * 13 + 1}
			width="11"
			height="11"
			fill={i === 5 ? 'var(--copper)' : 'none'}
			stroke="var(--copper)"
			stroke-width="1"
		/>
	{/each}
</svg>

<style>
	.mark {
		display: block;
		flex: none;
	}
</style>
