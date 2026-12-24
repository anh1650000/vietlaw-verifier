<script setup>
import { computed } from 'vue'

const props = defineProps({
  text: {
    type: String,
    default: '',
  },
  position: {
    type: String,
    default: 'top',
  },
})

const posClasses = computed(() => {
  switch (props.position) {
    case 'bottom':
      return 'top-full left-1/2 -translate-x-1/2 mt-2'
    case 'left':
      return 'right-full top-1/2 -translate-y-1/2 mr-2'
    case 'right':
      return 'left-full top-1/2 -translate-y-1/2 ml-2'
    default:
      return 'bottom-full left-1/2 -translate-x-1/2 mb-2'
  }
})
</script>

<template>
  <span class="group/tip relative inline-flex max-w-full align-middle">
    <slot />
    <span
      v-if="text"
      role="tooltip"
      class="pointer-events-none invisible absolute z-40 w-max max-w-[240px] whitespace-normal rounded-lg bg-slate-900 px-2.5 py-1.5 text-center text-[11px] font-normal leading-snug text-white opacity-0 shadow-lg transition-opacity duration-150 group-hover/tip:visible group-hover/tip:opacity-100 group-focus-within/tip:visible group-focus-within/tip:opacity-100"
      :class="posClasses"
    >
      {{ text }}
    </span>
  </span>
</template>
