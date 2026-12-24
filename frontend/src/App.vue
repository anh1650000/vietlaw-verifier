<script setup>
import { computed, onMounted, ref } from 'vue'
import {
  BarChart3,
  FileText,
  Image as ImageIcon,
  Languages,
  Menu,
  Scale,
  X,
} from 'lucide-vue-next'
import { getHealth } from './api/client'
import ImageVerifier from './components/ImageVerifier.vue'
import MetricsDashboard from './components/MetricsDashboard.vue'
import SourceDocModal from './components/SourceDocModal.vue'
import TextVerifier from './components/TextVerifier.vue'
import { locale, t, toggleLocale } from './i18n'

const activeTab = ref('text')
const mobileMenuOpen = ref(false)
const activeSourceDoc = ref(null)
const healthState = ref('checking') // 'checking' | 'live' | 'standby'
const modelLoaded = ref(false)

onMounted(async () => {
  try {
    const h = await getHealth()
    modelLoaded.value = Boolean(h?.model_loaded)
    healthState.value = h?.model_loaded ? 'live' : 'standby'
  } catch {
    modelLoaded.value = false
    healthState.value = 'standby'
  }
})

const navItems = computed(() => [
  { id: 'text', label: t.value.nav.text, icon: FileText },
  { id: 'image', label: t.value.nav.image, icon: ImageIcon },
  { id: 'metrics', label: t.value.nav.metrics, icon: BarChart3 },
])

const heroCopy = computed(() => {
  if (activeTab.value === 'image') {
    return { title: t.value.hero.imageTitle, desc: t.value.hero.imageDesc }
  }
  if (activeTab.value === 'metrics') {
    return { title: t.value.hero.metricsTitle, desc: t.value.hero.metricsDesc }
  }
  return { title: t.value.hero.textTitle, desc: t.value.hero.textDesc }
})

function selectTab(id) {
  activeTab.value = id
  mobileMenuOpen.value = false
}

function openSourceDoc(doc) {
  activeSourceDoc.value = doc
}
</script>

<template>
  <div class="flex min-h-screen flex-col bg-slate-50 text-slate-900">
    <!-- Sticky Header -->
    <header class="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div class="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <!-- Brand -->
        <button
          type="button"
          class="flex items-center gap-2.5 text-left"
          @click="selectTab('text')"
        >
          <span class="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-legal-900 text-white">
            <Scale class="h-5 w-5" aria-hidden="true" />
          </span>
          <div class="leading-tight">
            <div class="text-sm font-bold tracking-tight text-slate-900 sm:text-base">
              VietLaw Verifier
            </div>
            <div class="hidden text-[11px] text-slate-500 sm:block">
              {{ t.brandSubtitle }}
            </div>
          </div>
        </button>

        <!-- Desktop Navigation -->
        <nav class="hidden items-center gap-1 md:flex" aria-label="Main navigation">
          <button
            v-for="item in navItems"
            :key="item.id"
            type="button"
            class="inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-sm font-medium transition-colors duration-200"
            :class="
              activeTab === item.id
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            "
            @click="selectTab(item.id)"
          >
            <component :is="item.icon" class="h-4 w-4" aria-hidden="true" />
            <span>{{ item.label }}</span>
          </button>
        </nav>

        <!-- Right Utility Controls -->
        <div class="flex items-center gap-2">
          <span
            class="hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium sm:inline-flex"
            :class="
              healthState === 'live'
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                : 'border-slate-200 bg-slate-100 text-slate-600'
            "
          >
            <span
              class="h-1.5 w-1.5 rounded-full"
              :class="healthState === 'live' ? 'bg-emerald-600' : 'bg-slate-400'"
            />
            <span>{{ t.status[healthState] }}</span>
          </span>

          <button
            type="button"
            class="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 transition-colors duration-200 hover:bg-slate-100"
            :aria-label="locale === 'vi' ? 'Switch to English' : 'Chuyển sang Tiếng Việt'"
            @click="toggleLocale"
          >
            <Languages class="h-3.5 w-3.5" aria-hidden="true" />
            <span>{{ locale === 'vi' ? 'EN' : 'VI' }}</span>
          </button>

          <button
            type="button"
            class="inline-flex items-center justify-center rounded-lg border border-slate-200 bg-white p-2 text-slate-700 transition-colors duration-200 hover:bg-slate-100 md:hidden"
            :aria-label="mobileMenuOpen ? 'Close menu' : 'Open menu'"
            @click="mobileMenuOpen = !mobileMenuOpen"
          >
            <X v-if="mobileMenuOpen" class="h-4 w-4" aria-hidden="true" />
            <Menu v-else class="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      </div>

      <!-- Mobile Navigation Drawer -->
      <div v-if="mobileMenuOpen" class="border-t border-slate-200 bg-white px-4 py-3 md:hidden">
        <div class="flex flex-col gap-1">
          <button
            v-for="item in navItems"
            :key="item.id"
            type="button"
            class="flex items-center gap-2 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors duration-200"
            :class="
              activeTab === item.id
                ? 'bg-slate-900 text-white'
                : 'text-slate-700 hover:bg-slate-100'
            "
            @click="selectTab(item.id)"
          >
            <component :is="item.icon" class="h-4 w-4" aria-hidden="true" />
            <span>{{ item.label }}</span>
          </button>
        </div>
      </div>
    </header>

    <!-- Main Content -->
    <main class="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 sm:py-8 lg:px-8">
      <div class="mb-6 max-w-3xl">
        <h1 class="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
          {{ heroCopy.title }}
        </h1>
        <p class="mt-2 text-sm leading-relaxed text-slate-600 sm:text-base">
          {{ heroCopy.desc }}
        </p>
      </div>

      <TextVerifier
        v-show="activeTab === 'text'"
        :model-loaded="modelLoaded"
        @open-source="openSourceDoc"
      />
      <ImageVerifier
        v-show="activeTab === 'image'"
        @open-source="openSourceDoc"
      />
      <MetricsDashboard v-if="activeTab === 'metrics'" />
    </main>

    <!-- Minimal Footer -->
    <footer class="border-t border-slate-200 bg-white">
      <div class="mx-auto flex max-w-6xl flex-col items-start justify-between gap-2 px-4 py-5 text-xs text-slate-500 sm:flex-row sm:items-center sm:px-6 lg:px-8">
        <p>{{ t.footer.note }}</p>
        <p class="font-medium text-slate-600">{{ t.footer.author }}</p>
      </div>
    </footer>

    <!-- Floating Source Document Modal -->
    <SourceDocModal :source-doc="activeSourceDoc" @close="activeSourceDoc = null" />
  </div>
</template>
