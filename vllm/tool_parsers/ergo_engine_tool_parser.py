# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from xgrammar import StructuralTag

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.engine.registered_adapters import ErgoParserToolAdapter
from vllm.tokenizers.ergo import FUNCTION_START, INTERACTION_END
from vllm.tool_parsers.structural_tag_registry import resolve_token_names
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel


class ErgoEngineToolParser(ErgoParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "ergo"
    # Calls are framed by CONTROL ids, so `auto` holds them to a declared tool
    # even without a strict tool; arguments stay free unless the tool is strict.
    default_tool_strict_level = ToolStrictLevel.FUNCTION

    def get_structural_tag(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        *,
        reasoning: bool = False,
        strict_level: ToolStrictLevel = ToolStrictLevel.AUTO,
    ) -> StructuralTag | None:
        tag = super().get_structural_tag(
            request, reasoning=reasoning, strict_level=strict_level
        )
        if tag is None:
            return None
        # ErgoTokenizer's xgrammar vocabulary hides CONTROL pieces from text, so
        # the markers are matched by id. Between calls the turn may only open a
        # call or end: no other special id.
        tokenizer = self.model_tokenizer
        control_ids = tokenizer.control_ids
        allowed = {
            control_ids[FUNCTION_START],
            control_ids[INTERACTION_END],
            tokenizer.eos_token_id,
        }
        tag.format.exclude_tokens = [
            token_id
            for token_id in tokenizer.all_special_ids
            if token_id not in allowed
        ]
        return resolve_token_names(tag, control_ids)
