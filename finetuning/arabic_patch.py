# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Runtime monkey-patch for the upstream qwen_tts package.

Importing this module wraps Qwen3TTSForConditionalGeneration.generate so
that the first generated talker token (BOS) is trimmed from each item in
the returned (talker_codes_list, talker_hidden_states_list) tuple.

Without this trim, the codec tokenizer decodes the BOS token as a short
audio artifact at the start of every utterance. The same change applied
directly to qwen_tts source is in patches/skip_bos_in_decode.patch.

Use:
    import arabic_patch  # noqa: F401 — must be imported before generation
    from qwen_tts import Qwen3TTSModel
    ...
"""
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration

_already_patched = getattr(Qwen3TTSForConditionalGeneration, "_arabic_bos_trim_patched", False)

if not _already_patched:
    _original_generate = Qwen3TTSForConditionalGeneration.generate

    def _patched_generate(self, *args, **kwargs):
        talker_codes_list, talker_hidden_states_list = _original_generate(self, *args, **kwargs)
        talker_codes_list = [c[1:] for c in talker_codes_list]
        talker_hidden_states_list = [h[1:] for h in talker_hidden_states_list]
        return talker_codes_list, talker_hidden_states_list

    Qwen3TTSForConditionalGeneration.generate = _patched_generate
    Qwen3TTSForConditionalGeneration._arabic_bos_trim_patched = True
