// k6 load test for POST /v1/chat/completions.
//   MODE=nocache  every prompt is unique, temperature 0.7: always goes upstream
//   MODE=cache    20 fixed prompts, temperature 0: served from Redis after the first call
//   MODE=failover like nocache; bench.sh breaks a provider during the run
import http from 'k6/http';
import exec from 'k6/execution';
import { Counter } from 'k6/metrics';

const BASE = __ENV.BASE_URL || 'http://gateway:8000';
const KEY = __ENV.API_KEY || 'dev-key-change-me';
const MODE = __ENV.MODE || 'nocache';
const RATE = parseInt(__ENV.RATE || '100', 10);
const DURATION = __ENV.DURATION || '30s';
const NAME = __ENV.NAME || MODE;

const served = new Counter('served'); // tagged with the provider that answered
const cacheHits = new Counter('cache_hits');

const PROMPTS = [
  'Что такое идемпотентность?', 'Объясни CAP-теорему', 'Зачем нужен индекс в БД?',
  'Что такое event loop?', 'Чем процесс отличается от потока?', 'Что такое backpressure?',
  'Зачем нужен circuit breaker?', 'Что такое SSE?', 'Как работает HTTP keep-alive?',
  'Что такое materialized view?', 'Зачем нужен connection pool?', 'Что такое GIL?',
  'Как работает LRU-кэш?', 'Что такое шардирование?', 'Что такое репликация?',
  'Что такое rate limiting?', 'Зачем нужен message broker?', 'Что такое RAG?',
  'Что такое эмбеддинг?', 'Что такое токен в LLM?',
];

export const options = {
  discardResponseBodies: true,
  systemTags: ['status'],
  summaryTrendStats: ['avg', 'med', 'p(90)', 'p(95)', 'p(99)', 'max'],
  scenarios: {
    chat: {
      executor: 'constant-arrival-rate',
      rate: RATE,
      timeUnit: '1s',
      duration: DURATION,
      preAllocatedVUs: Math.min(RATE * 2, 400),
      maxVUs: 2000,
    },
  },
};

const PARAMS = {
  headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${KEY}` },
  timeout: '60s',
};

export default function () {
  const prompt = PROMPTS[exec.scenario.iterationInTest % PROMPTS.length];
  const cached = MODE === 'cache';
  const body = JSON.stringify({
    model: 'cheap',
    messages: [{ role: 'user', content: cached ? prompt : `${prompt} (#${exec.scenario.iterationInTest})` }],
    temperature: cached ? 0 : 0.7,
  });
  const res = http.post(`${BASE}/v1/chat/completions`, body, PARAMS);
  served.add(1, { provider: res.headers['X-Gateway-Provider'] || `error_${res.status}` });
  if (res.headers['X-Cache'] === 'HIT') cacheHits.add(1);
}

export function handleSummary(data) {
  const m = data.metrics;
  const d = m.http_req_duration.values;
  const out = {
    name: NAME,
    mode: MODE,
    target_rps: RATE,
    duration: DURATION,
    requests: m.http_reqs.values.count,
    rps: Math.round(m.http_reqs.values.rate),
    failed_rate: m.http_req_failed.values.rate,
    cache_hits: m.cache_hits ? m.cache_hits.values.count : 0,
    p50_ms: d.med,
    p95_ms: d['p(95)'],
    p99_ms: d['p(99)'],
    max_ms: d.max,
  };
  return {
    stdout: JSON.stringify(out, null, 2) + '\n',
    [`/results/${NAME}.json`]: JSON.stringify(out, null, 2),
  };
}
