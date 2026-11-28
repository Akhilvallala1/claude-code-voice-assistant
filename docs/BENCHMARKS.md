# Benchmarks

All numbers were observed on one dev box on 2026-11-28: **8 vCPU x86_64, CPU only (no GPU)**, sherpa-onnx 1.13.8.
Reproduce with `claude-talk bench` (STT/TTS) and `python scripts/e2e_wav.py OUT_DIR --cold 4 --warm` (end to end).
Test audio is synthesized locally and kept in the cache dir or OUT_DIR, never in the repo.

Caveat: the test utterances come from TTS voices (Piper lessac, Piper amy, Kokoro), not from real people. That
makes them cleaner than real microphone speech, so the WER numbers are optimistic. Use them to compare models.

## 1. STT (`claude-talk bench`, 18 utterances = 6 prompts x 3 voices, 3 decodes each)

Each wav has 0.3 s of leading silence and 0.4 s of trailing silence, which is about the endpoint silence the STT
also sees live. **Post-end latency** is the compute time after the utterance has ended. Offline models decode the
whole segment. The streaming zipformer is fed 10 ms chunks "while speaking", and only its final flush is timed.
WER is computed after lowercasing, removing punctuation and mapping digits to words ("2+2" counts the same as "two plus two").

| model | size MB | threads | WER | post-end median | p90 | RTF |
|---|---|---|---|---|---|---|
| moonshine-tiny-en | 30 | 1 / 2 / 4 | 6.2% | 41 / 33 / 27 ms | 53 / 41 / 34 ms | 0.015 / 0.012 / 0.010 |
| **moonshine-base-en** (default) | 111 | 1 / 2 / 4 | 2.4% | 91 / 58 / 42 ms | 117 / 79 / 55 ms | 0.033 / 0.023 / 0.016 |
| whisper-tiny-en (int8) | 118 | 1 / 2 / 4 | 0.0% | 257 / 158 / 119 ms | 302 / 193 / 154 ms | 0.096 / 0.059 / 0.045 |
| whisper-base-en (int8) | 209 | 1 / 2 / 4 | 4.6% | 466 / 279 / 203 ms | 549 / 315 / 237 ms | 0.249 / 0.101 / 0.072 |
| streaming-zipformer (Kroko 2025-08-06) | 57 | 1 / 2 / 4 | 0.0 / 0.0 / 1.7% | 33 / 25 / 26 ms | 61 / 47 / 49 ms | 0.033 / 0.025 / 0.027 |
| streaming-zipformer-20m (2023-02-17, int8) | 128 | 2 | 50.5% | 19 ms | 22 ms | 0.027 |

Notes:
- Whisper's WER differences come from things like "read me" vs "readme" (normalized) and "2+2". Whisper is 3 to 5 times slower after the endpoint.
- The streaming zipformer first used 0.3 s and then 0.8 s of tail padding. It dropped the last word ("what is two plus") with 41% and later 1.6 to 4.8% WER. It needs about 1.2 s of audio after the speech before it emits the final tokens. With 1.5 s of padding (this costs about 25 ms of compute, not wall time) it reached 0 to 1.7% WER. This was a bug found and fixed in this stage, and a regression test covers it.
- The 20M streaming zipformer loses the first word of almost every utterance. It is listed but not recommended.

## 2. TTS (one sentence, "Two plus two is four, and that is the whole answer.", 5 runs after a warm-up)

sherpa-onnx synthesizes one sentence per callback, so "first chunk" is the time to synthesize the whole first sentence.

| voice | sample rate | threads | first chunk median | p90 | RTF |
|---|---|---|---|---|---|
| **piper-lessac-medium** (default) | 22.05 kHz | 1 / 2 / 4 | 538 / 436 / 410 ms | 605 / 478 / 458 ms | 0.22 / 0.17 / 0.17 |
| piper-amy-low | 16 kHz | 1 / 2 / 4 | 398 / 345 / 309 ms | 410 / 364 / 318 ms | 0.13 / 0.11 / 0.10 |
| kokoro-en int8 | 24 kHz | 1 / 2 / 4 | 4204 / 3048 / 2576 ms | 4355 / 3125 / 2620 ms | 1.48 / 1.06 / 0.89 |

First-chunk time depends on sentence length (lessac, 4 threads): "Two plus two." 133 ms, "Two plus two is four." 198 ms, "The capital of France is Paris." 239 ms, an 8-word sentence with a comma 338 ms. With 4 threads, amy-low is only 5 to 30 ms faster on short sentences. Kokoro is slower than real time on this CPU, so it is unusable for live replies.

## 3. End to end, `--wav` mode, real VAD + STT + Claude (SDK) + TTS

How it was measured:
- Input wavs are TTS-generated questions at 16 kHz with 0.5 s of leading silence. Each one is fed **in real time** (10 ms frames paced by the wall clock), so latencies are wall-clock, the same as with a microphone.
- **End of speech** (`speech_end`, t = 0) is the time of the last voiced VAD frame. The endpoint fires after the configured endpoint silence (`endpoint`), and that wait **is included** in the total. Final config: 350 ms.
- **first_audio_out** is the moment the first TTS chunk is handed to the output (the playback buffer starts playing it).
- Cold run: one fresh `claude-talk` process per question (connect, model load and warm-up happen before the speech). Warm run: one session that handles 6 questions in a row, 10 s apart.
- Permission mode plan, default Claude model, `--speak-position end`, a temp cwd containing 2 small files.
- Raw JSONL with the transcript, reply and spoken text for each turn is kept outside the repo.

### Final defaults (moonshine-base-en, piper-lessac-medium, 4 threads, endpoint 350 ms, first clause 40 chars): 10 turns

| mark (ms after end of speech) | median | p90 |
|---|---|---|
| endpoint fired | 350 | 350 |
| stt_done | 397 | 407 |
| first_delta (Claude's first token) | 1073 | 1636 |
| first_sentence_ready (spoken sentence complete) | 1371 | 1921 |
| tts_first_chunk | 1610 | 1798 |
| **first_audio_out (total)** | **1614** | **1799** |

Cold sessions: median 1719 ms (n = 4). Warm session: median 1554 ms (n = 6). The tool turn ("list the files...") gets its first audio from the "Running a command." status line, at 1499 ms.

Split for the 9 non-tool turns:
- **Our overhead** (endpoint wait, STT, TTS and output): median **664 ms**, p90 732 ms. About 350 of that is the endpoint wait, about 47 is STT, about 240 is TTS and about 5 is output.
- **Claude** (request sent until the spoken sentence is complete, which includes time to first token): median **966 ms**, p90 1121 ms. Time to first token alone was about 680 ms. We do not control this part.

**Result: the 1.0 to 1.5 s target is missed.** The median is about 1.6 s. The warm-session median, 1.55 s, is close. Claude alone takes about 1 s, so even with zero local overhead the total would be about 1 s.

### Before/after of each change (warm session of 6 turns unless noted, n = turns)

| config | n | total median | total p90 | endpoint | STT | Claude TTFT | Claude to sentence | TTS first chunk | our overhead | Claude |
|---|---|---|---|---|---|---|---|---|---|---|
| stage-2 defaults (tiny, lessac, 2 thr, 450 ms) | 7 | 1920 | 2281 | 450 | 30 | 733 | 404 | 289 | 787 | 1162 |
| + stricter prompt (short answer = tag only) | 6 | 1700 | 1774 | 450 | 35 | 654 | 300 | 255 | 748 | 978 |
| + endpoint 300 ms | 6 | 1689 | 2044 | 300 | 32 | 878 | 315 | 270 | 610 | 1107 |
| + first clause flush 20 chars | 5 | 1647 | 2049 | 300 | 34 | 721 | 317 | 266 | 608 | 1039 |
| + speak-position start | 6 | 1678 | 1807 | 300 | 62 | 635 | 279 | 320 | 684 | 974 |
| + 4 threads | 6 | 1539 | 1634 | 300 | 29 | 635 | 295 | 243 | 579 | 953 |
| + piper-amy-low | 6 | 1480 | 1504 | 300 | 31 | 614 | 296 | 226 | 561 | 912 |
| + moonshine-base-en | 6 | 1615 | 1700 | 300 | 61 | 611 | 306 | 257 | 623 | 948 |
| + streaming-zipformer (0.8 s pad, bug) | 3 | 2070 | 2318 | 300 | 2 | 1278 | 331 | 430 | 739 | 1511 |
| streaming-zipformer fixed, endpoint 350 (4 cold + 6 warm) | 10 | 1638 | 1776 | 350 | 33 | 689 | 322 | 263 | 649 | 1016 |
| **final defaults (4 cold + 6 warm)** | 10 | **1614** | **1799** | 350 | 47 | 676 | 296 | 254 | 661 | 969 |
| `--brain cli` (2 cold) | 2 | 2350 | 2566 | 350 | 30 | 1458 | 281 | 226 | 610 | 1739 |

Each row changes one thing on top of the row before it ("+" rows build on `endpoint 300`). The Claude columns vary by
±150 ms between runs even with identical settings, so differences under about 100 ms are noise.

What helped, and was kept:
- **Prompt**: short answers are now just `<spoken>...</spoken>`, without a duplicate on-screen copy, and plan mode no longer talks about "plans". This cut about 100 ms of Claude generation before the tag. The model follows the rule most of the time, not always.
- **Endpoint** 450 to 350 ms saves 100 ms (300 ms would save 150; see below).
- **4 threads** per model: TTS first chunk about 25 ms faster, STT a little faster.
- **Model prewarm**: one dummy TTS synthesis and one STT decode at startup (already in stage 2), and the SDK client is connected before listening starts.

What was measured but not adopted, or is neutral:
- **Streaming zipformer A/B**: post-endpoint STT 33 ms vs 47 ms for moonshine-base (in session). The gain of about 15 ms is negligible. In e2e it dropped the first word in 2 of 10 turns ("is the capital of France", "Color is the sky") and once added a stray syllable ("hereent"). moonshine-base made 1 error in its 16 e2e turns ("The color is the sky"; "2 plus 2" counts as correct). Kept as the opt-in `--stt streaming-zipformer`. Default is **moonshine-base-en**.
- **moonshine-tiny**: 25 ms faster than base, but 6.2% WER, and it misheard "two plus two" as "too plus, too" and "list" as "lift". Not worth it.
- **piper-amy-low**: 5 to 30 ms faster with 4 threads and lower quality (16 kHz). Kept as an option.
- **--speak-position start**: no gain on short answers, where the reply is only the tag in both modes. It mainly helps long or tool-heavy replies. Kept as an option.
- **First clause flush**: neutral on these short answers. Enabled at 40 chars, so it only triggers on long first sentences, where waiting for the full sentence costs the most TTS time (about 340 ms for 8 words).
- **Haiku / Sonnet** (`--model`): direct brain probe, 3 short questions each. Time to first token was 508 to 727 ms (default), 518 to 712 ms (haiku), 558 to 707 ms (sonnet). No measurable gain, so the default is unchanged.
- **Splitting the first sentence after a few words**: could save about 70 to 100 ms of TTS ("Two plus two." 133 ms vs the full sentence 198 ms), but it makes an audible prosody break. Not done.
- **Canned acknowledgement ("Okay.")**: rejected. It would make first_audio_out look fast without saying anything useful.
- **A warm-up query to Claude at startup**: rejected. It costs subscription usage and adds a fake turn to the conversation. Cold first turns are about 170 ms slower than warm turns.

### Endpoint silence vs false endpoints

Five sentences with commas, ellipses and hesitations were synthesized with 3 voices. A false endpoint is one sentence split into two or more utterances.

| endpoint | lessac | amy | kokoro |
|---|---|---|---|
| 250 ms | 0/5 | 0/5 | 2 splits |
| 300 ms | 0/5 | 0/5 | 0/5 |
| 350 to 450 ms | 0/5 | 0/5 | 0/5 |

Real people pause longer than TTS voices, so **350 ms** was chosen as a margin over the observed 250 ms failure. As a
mitigation, if an endpoint fires mid-thought and the user keeps talking before any reply audio plays, the
interrupted words are now prepended to the next utterance, so nothing is lost. Raise `--endpoint-ms` if you pause a lot.
