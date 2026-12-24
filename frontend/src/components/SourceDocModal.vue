<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import {
  BookOpen,
  Calendar,
  Check,
  Copy,
  ExternalLink,
  FileText,
  Info,
  Scale,
  Tag,
  X,
} from 'lucide-vue-next'
import { resolveExternalDocUrl } from '../api/client'
import { t } from '../i18n'

const props = defineProps({
  sourceDoc: {
    type: Object,
    default: null,
  },
})

const emit = defineEmits(['close'])
const copied = ref(false)

const externalUrl = computed(() => resolveExternalDocUrl(props.sourceDoc))

const statusBadge = computed(() => {
  if (!props.sourceDoc) return null
  if (props.sourceDoc.effective_status === 'verified_interval') {
    return {
      label: t.value.modal.statusVerified,
      cls: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    }
  }
  return {
    label: t.value.modal.statusUnknown,
    cls: 'bg-slate-100 text-slate-700 border-slate-200',
  }
})

function onKeydown(e) {
  if (e.key === 'Escape' && props.sourceDoc) {
    emit('close')
  }
}

watch(
  () => props.sourceDoc,
  (val) => {
    if (val) {
      document.body.style.overflow = 'hidden'
      window.addEventListener('keydown', onKeydown)
      copied.value = false
    } else {
      document.body.style.overflow = ''
      window.removeEventListener('keydown', onKeydown)
    }
  },
  { immediate: true },
)

onBeforeUnmount(() => {
  document.body.style.overflow = ''
  window.removeEventListener('keydown', onKeydown)
})

async function copyFilePath() {
  const pathText = props.sourceDoc?.relative_path || props.sourceDoc?.file_name || ''
  if (!pathText) return
  try {
    await navigator.clipboard.writeText(pathText)
    copied.value = true
    setTimeout(() => {
      copied.value = false
    }, 1800)
  } catch {
    copied.value = false
  }
}
</script>

<template>
  <Transition name="modal-fade">
    <div
      v-if="sourceDoc"
      class="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      aria-labelledby="source-modal-title"
      @click.self="emit('close')"
    >
      <Transition name="modal-panel" appear>
        <div
          class="flex max-h-[84vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xl"
        >
          <!-- Header -->
          <div class="flex items-start justify-between gap-4 border-b border-slate-200 px-5 py-4 sm:px-6">
            <div class="min-w-0">
              <div class="mb-1 flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-legal-900">
                <FileText class="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{{ t.modal.eyebrow }}</span>
              </div>
              <h2 id="source-modal-title" class="truncate text-base font-semibold text-slate-900 sm:text-lg">
                {{ sourceDoc.law_name || sourceDoc.doc_number || sourceDoc.file_name }}
              </h2>
              <p class="mt-0.5 text-sm text-slate-600">
                {{ sourceDoc.full_citation }}
              </p>
            </div>
            <button
              type="button"
              class="shrink-0 rounded-lg p-2 text-slate-500 transition-colors duration-200 hover:bg-slate-100 hover:text-slate-900"
              :aria-label="t.modal.close"
              @click="emit('close')"
            >
              <X class="h-5 w-5" aria-hidden="true" />
            </button>
          </div>

          <!-- Metadata grid -->
          <div class="grid grid-cols-1 gap-3 border-b border-slate-200 bg-slate-50/80 px-5 py-3.5 text-xs sm:grid-cols-2 sm:px-6">
            <div class="flex items-start gap-2">
              <FileText class="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" aria-hidden="true" />
              <div class="min-w-0">
                <div class="text-slate-500">{{ t.modal.fileName }}</div>
                <div class="truncate font-mono font-medium text-slate-900">
                  {{ sourceDoc.file_name || '—' }}
                </div>
              </div>
            </div>
            <div class="flex items-start gap-2">
              <Scale class="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" aria-hidden="true" />
              <div>
                <div class="text-slate-500">{{ t.modal.docNumber }}</div>
                <div class="font-medium text-slate-900">{{ sourceDoc.doc_number || '—' }}</div>
              </div>
            </div>
            <div class="flex items-start gap-2">
              <Tag class="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" aria-hidden="true" />
              <div>
                <div class="text-slate-500">{{ t.modal.domain }}</div>
                <div class="font-medium text-slate-900">{{ sourceDoc.domain || '—' }}</div>
              </div>
            </div>
            <div class="flex items-start gap-2">
              <Calendar class="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" aria-hidden="true" />
              <div>
                <div class="text-slate-500">{{ t.modal.year }}</div>
                <div class="flex flex-wrap items-center gap-2 font-medium text-slate-900">
                  <span class="tabular-nums">{{ sourceDoc.year || '—' }}</span>
                  <span
                    v-if="statusBadge"
                    class="inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium"
                    :class="statusBadge.cls"
                  >
                    {{ statusBadge.label }}
                  </span>
                </div>
              </div>
            </div>
          </div>

          <!-- Scrollable body -->
          <div class="flex-1 space-y-5 overflow-y-auto px-5 py-5 sm:px-6">
            <section class="rounded-xl border border-blue-200 bg-blue-50/60 p-4">
              <div class="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-legal-900">
                <BookOpen class="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{{ t.modal.excerptTitle }}</span>
              </div>
              <p v-if="sourceDoc.context" class="mb-2 text-xs leading-relaxed text-slate-600">
                {{ sourceDoc.context }}
              </p>
              <p class="whitespace-pre-wrap text-sm font-medium leading-relaxed text-slate-900">
                {{ sourceDoc.excerpt }}
              </p>
            </section>

            <section>
              <h3 class="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                {{ t.modal.fullArticleTitle }}
              </h3>
              <div
                class="whitespace-pre-wrap rounded-xl border border-slate-200 bg-white p-4 text-sm leading-relaxed text-slate-700"
              >
                {{ sourceDoc.article_content || sourceDoc.excerpt }}
              </div>
            </section>
          </div>

          <!-- Footer: External Vercel Portfolio DB Link slot -->
          <div class="border-t border-slate-200 bg-slate-50 px-5 py-4 sm:px-6">
            <div v-if="externalUrl" class="flex flex-wrap items-center justify-between gap-3">
              <p class="text-xs text-slate-600">
                <span class="font-mono text-slate-800">{{ sourceDoc.relative_path || sourceDoc.file_name }}</span>
              </p>
              <div class="flex items-center gap-2">
                <button
                  type="button"
                  class="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition-colors duration-200 hover:bg-slate-100"
                  @click="copyFilePath"
                >
                  <Check v-if="copied" class="h-3.5 w-3.5 text-emerald-700" aria-hidden="true" />
                  <Copy v-else class="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{{ copied ? t.modal.copied : t.modal.copyPath }}</span>
                </button>
                <a
                  :href="externalUrl"
                  target="_blank"
                  rel="noopener noreferrer"
                  class="inline-flex items-center gap-1.5 rounded-lg bg-legal-900 px-3.5 py-2 text-xs font-semibold text-white transition-colors duration-200 hover:bg-legal-800"
                >
                  <span>{{ t.modal.openExternal }}</span>
                  <ExternalLink class="h-3.5 w-3.5" aria-hidden="true" />
                </a>
              </div>
            </div>

            <div v-else class="space-y-3">
              <div class="flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50/80 p-3">
                <Info class="mt-0.5 h-4 w-4 shrink-0 text-amber-800" aria-hidden="true" />
                <div class="text-xs leading-relaxed text-amber-900">
                  <div class="font-semibold">{{ t.modal.pendingStorageTitle }}</div>
                  <p class="mt-0.5 text-amber-800">{{ t.modal.pendingStorageDesc }}</p>
                </div>
              </div>
              <div class="flex flex-wrap items-center justify-between gap-2">
                <span class="truncate font-mono text-xs text-slate-600">
                  {{ sourceDoc.relative_path || sourceDoc.file_name }}
                </span>
                <div class="flex items-center gap-2">
                  <button
                    type="button"
                    class="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors duration-200 hover:bg-slate-100"
                    @click="copyFilePath"
                  >
                    <Check v-if="copied" class="h-3.5 w-3.5 text-emerald-700" aria-hidden="true" />
                    <Copy v-else class="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{{ copied ? t.modal.copied : t.modal.copyPath }}</span>
                  </button>
                  <button
                    type="button"
                    class="rounded-lg bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white transition-colors duration-200 hover:bg-slate-800"
                    @click="emit('close')"
                  >
                    {{ t.modal.close }}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </Transition>
    </div>
  </Transition>
</template>
