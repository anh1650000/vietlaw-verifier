<script setup>
import { ref } from 'vue'
import {
  AlertCircle,
  Loader2,
  Search,
  SlidersHorizontal,
  Sparkles,
  Trash2,
} from 'lucide-vue-next'
import { verifyText } from '../api/client'
import { QUICK_EXAMPLES, buildSampleTextResponse } from '../data/samplePreview'
import { t } from '../i18n'
import UiTooltip from './UiTooltip.vue'
import VerdictCard from './VerdictCard.vue'

defineProps({
  modelLoaded: {
    type: Boolean,
    default: false,
  },
})

const emit = defineEmits(['open-source'])

const textInput = ref(QUICK_EXAMPLES[0])
const topK = ref(5)
const alphaDense = ref(0.25)
const asOf = ref(new Date().toISOString().slice(0, 10))
const showSettings = ref(false)
const loading = ref(false)
const errorMsg = ref('')
const response = ref(null)

function pickExample(example) {
  textInput.value = example
}

async function runVerification() {
  if (!textInput.value.trim()) return
  loading.value = true
  errorMsg.value = ''
  try {
    response.value = await verifyText({
      text: textInput.value.trim(),
      top_k: Number(topK.value),
      alpha_dense: Number(alphaDense.value),
      as_of: asOf.value || null,
    })
  } catch (err) {
    errorMsg.value = err?.message || 'Unexpected error'
    response.value = null
  } finally {
    loading.value = false
  }
}

function loadSamplePreview() {
  errorMsg.value = ''
  response.value = buildSampleTextResponse()
}

function clearResults() {
  response.value = null
  errorMsg.value = ''
}
</script>

<template>
  <div class="space-y-6">
    <section class="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6">
      <div class="mb-2 flex items-center justify-between gap-3">
        <label for="legal-claim-input" class="text-sm font-semibold text-slate-900">
          {{ t.text.label }}
        </label>
        <UiTooltip :text="t.tips.settingsToggle" position="left">
          <button
            type="button"
            class="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium text-slate-600 transition-colors duration-200 hover:bg-slate-100 hover:text-slate-900"
            @click="showSettings = !showSettings"
          >
            <SlidersHorizontal class="h-3.5 w-3.5" aria-hidden="true" />
            <span>{{ t.text.settingsToggle }}</span>
          </button>
        </UiTooltip>
      </div>

      <textarea
        id="legal-claim-input"
        v-model="textInput"
        rows="4"
        class="w-full resize-y rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm leading-relaxed text-slate-900 placeholder:text-slate-400 transition-colors duration-200 hover:border-slate-400 focus:border-legal-900 focus:outline-none focus:ring-2 focus:ring-legal-900/20"
        :placeholder="t.text.placeholder"
      />

      <div class="mt-3 flex flex-wrap items-center gap-2">
        <span class="text-xs font-medium text-slate-500">{{ t.text.quickExamples }}</span>
        <button
          v-for="(ex, i) in QUICK_EXAMPLES"
          :key="i"
          type="button"
          :title="ex"
          class="max-w-full truncate rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs text-slate-700 transition-colors duration-200 hover:border-legal-900/40 hover:bg-blue-50/50 hover:text-legal-900 sm:max-w-[300px]"
          @click="pickExample(ex)"
        >
          {{ ex }}
        </button>
      </div>

      <div
        v-if="showSettings"
        class="mt-4 grid grid-cols-1 gap-4 rounded-xl border border-slate-200 bg-slate-50 p-4 sm:grid-cols-3"
      >
        <div>
          <UiTooltip :text="t.tips.asOf" position="top">
            <label for="as-of-input" class="mb-1 inline-block text-xs font-medium text-slate-700 underline decoration-slate-300 decoration-dotted underline-offset-4">
              {{ t.text.asOf }}
            </label>
          </UiTooltip>
          <input
            id="as-of-input"
            v-model="asOf"
            type="date"
            class="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-900"
          />
        </div>
        <div>
          <div class="mb-1 flex items-center justify-between text-xs font-medium text-slate-700">
            <UiTooltip :text="t.tips.topK" position="top">
              <label for="topk-input" class="underline decoration-slate-300 decoration-dotted underline-offset-4">
                {{ t.text.topK }}
              </label>
            </UiTooltip>
            <span class="tabular-nums font-semibold text-legal-900">{{ topK }}</span>
          </div>
          <input
            id="topk-input"
            v-model.number="topK"
            type="range"
            min="1"
            max="10"
            step="1"
            class="mt-2.5 w-full accent-legal-900"
          />
        </div>
        <div>
          <div class="mb-1 flex items-center justify-between text-xs font-medium text-slate-700">
            <UiTooltip :text="t.tips.alphaDense" position="top">
              <label for="alpha-input" class="underline decoration-slate-300 decoration-dotted underline-offset-4">
                {{ t.text.alphaDense }}
              </label>
            </UiTooltip>
            <span class="tabular-nums font-semibold text-legal-900">{{ Number(alphaDense).toFixed(2) }}</span>
          </div>
          <input
            id="alpha-input"
            v-model.number="alphaDense"
            type="range"
            min="0"
            max="1"
            step="0.05"
            class="mt-2.5 w-full accent-legal-900"
          />
        </div>
      </div>

      <div class="mt-5 flex flex-wrap items-center gap-3">
        <UiTooltip :text="t.tips.verifyText" position="top">
          <button
            type="button"
            :disabled="loading || !textInput.trim()"
            class="inline-flex items-center gap-2 rounded-xl bg-legal-900 px-5 py-2.5 text-sm font-semibold text-white transition-colors duration-200 hover:bg-legal-800 disabled:cursor-not-allowed disabled:opacity-60"
            @click="runVerification"
          >
            <Loader2 v-if="loading" class="h-4 w-4 animate-spin" aria-hidden="true" />
            <Search v-else class="h-4 w-4" aria-hidden="true" />
            <span>{{ loading ? t.text.verifying : t.text.verifyBtn }}</span>
          </button>
        </UiTooltip>

        <UiTooltip :text="t.tips.samplePreview" position="top">
          <button
            type="button"
            class="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-800 transition-colors duration-200 hover:bg-slate-50"
            @click="loadSamplePreview"
          >
            <Sparkles class="h-4 w-4 text-legal-900" aria-hidden="true" />
            <span>{{ t.text.sampleBtn }}</span>
          </button>
        </UiTooltip>

        <UiTooltip v-if="response" :text="t.tips.clearResults" position="left">
          <button
            type="button"
            class="ml-auto inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-medium text-slate-600 transition-colors duration-200 hover:bg-slate-100 hover:text-slate-900"
            @click="clearResults"
          >
            <Trash2 class="h-3.5 w-3.5" aria-hidden="true" />
            <span>{{ t.text.clearBtn }}</span>
          </button>
        </UiTooltip>
      </div>

      <p
        v-if="!modelLoaded && !response && !errorMsg"
        class="mt-4 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-xs text-slate-600"
      >
        {{ t.text.standbyNotice }}
      </p>

      <div
        v-if="errorMsg"
        class="mt-4 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900"
        role="alert"
      >
        <AlertCircle class="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
        <div>
          <div class="font-semibold">{{ t.text.errorTitle }}</div>
          <p class="mt-0.5 text-xs leading-relaxed text-rose-800">{{ errorMsg }}</p>
        </div>
      </div>
    </section>

    <section v-if="response && response.results?.length" class="space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h3 class="text-base font-semibold text-slate-900">
          {{ t.text.resultsHeading }}
        </h3>
        <span class="tabular-nums text-xs font-medium text-slate-600">
          {{ response.claim_count }} {{ t.text.claimsFound }}
        </span>
      </div>

      <VerdictCard
        v-for="(res, idx) in response.results"
        :key="idx"
        :result="res"
        :is-sample="Boolean(response.isSamplePreview)"
        @open-source="(doc) => emit('open-source', doc)"
      />
    </section>
  </div>
</template>
