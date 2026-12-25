<script setup lang="ts">
const paths = {
  wave: 'M2 10v4m4-8v12m4-15v18m4-14v10m4-12v14m4-9v4',
  upload: 'M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
  download: 'M12 3v13m-5-5 5 5 5-5M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3',
  tune: 'M3 6h4m4 0h10M3 18h10m4 0h4M7 3v6h4V3zM13 15v6h4v-6z',
  refresh: 'M20 10a8 8 0 1 0-1 6M20 4v6h-6',
  trash: 'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15m-9 4v7m4-7v7',
  back: 'M20 12H4m7-7-7 7 7 7',
  forward: 'M4 12h16m-7-7 7 7-7 7',
  edit: 'm4 16 13-13 4 4-13 13-5 1zM14 6l4 4',
  check: 'M4 12l5 5L20 6',
  list: 'M8 6h13M8 12h13M8 18h13M3 6h.5M3 12h.5M3 18h.5',
  headphones: 'M3 16v-4a9 9 0 0 1 18 0v4M3 14h5v7H5a2 2 0 0 1-2-2zM21 14h-5v7h3a2 2 0 0 0 2-2z',
  undo: 'M9 4 3 10l6 6M3 10h11a7 7 0 0 1 7 7v2',
  redo: 'm15 4 6 6-6 6m6-6H10a7 7 0 0 0-7 7v2',
  split: 'M12 3v18M3 7v10M7 10v4m10-4v4m4-7v10',
  play: 'M6 4v16l14-8z',
  pause: 'M6 4h4v16H6zM14 4h4v16h-4z',
  save: 'M4 3h13l4 4v14H3V3zM8 3v6h8V3M7 21v-8h10v8',
  more: 'M4 12h.5m7.25 0h.5m7.25 0h.5',
}
defineProps<{ name: keyof typeof paths }>()
</script>

<template>
  <svg class="ui-icon" aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor"
       :fill="name === 'play' || name === 'pause' ? 'currentColor' : 'none'"
       :stroke-width="name === 'more' ? 3 : 1.8" stroke-linecap="round" stroke-linejoin="round">
    <path :d="paths[name]" />
  </svg>
</template>
