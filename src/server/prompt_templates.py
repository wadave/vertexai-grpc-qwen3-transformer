# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Author: Dave Wang

"""
Prompt template system for consistent formatting across models.

This module provides server-side prompt formatting to ensure:
- Consistent turn structure regardless of client
- Proper special token placement
- Model-specific formatting requirements
"""

import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class PromptTemplate(ABC):
    """Abstract base class for prompt templates."""

    @abstractmethod
    def format_user_message(self, message: str) -> str:
        """
        Format a user message with appropriate special tokens.

        Args:
            message: Raw user message text

        Returns:
            Formatted message with model-specific tokens
        """
        pass

    @abstractmethod
    def format_assistant_message(self, message: str) -> str:
        """
        Format an assistant message with appropriate special tokens.

        Args:
            message: Raw assistant message text

        Returns:
            Formatted message with model-specific tokens
        """
        pass

    @abstractmethod
    def get_assistant_prefix(self) -> str:
        """
        Get the prefix that starts assistant responses.

        This is appended after the user message to prompt the model
        to generate an assistant response.

        Returns:
            Assistant response prefix
        """
        pass

    @abstractmethod
    def get_turn_separator(self) -> str:
        """
        Get the separator between conversation turns.

        Used for smart truncation to avoid breaking in the middle of a turn.

        Returns:
            Turn separator string (e.g., "<end_of_turn>")
        """
        pass


class Qwen3OmniTemplate(PromptTemplate):
    """
    Prompt template for Qwen3-Omni models.

    Format:
        <start_of_turn>user
        {user message}
        <end_of_turn>
        <start_of_turn>model
        {assistant message}
        <end_of_turn>
    """

    def format_user_message(self, message: str) -> str:
        """Format user message with Qwen3-Omni special tokens."""
        return f"<start_of_turn>user\n{message}\n<end_of_turn>\n"

    def format_assistant_message(self, message: str) -> str:
        """Format assistant message with Qwen3-Omni special tokens."""
        return f"<start_of_turn>model\n{message}\n<end_of_turn>\n"

    def get_assistant_prefix(self) -> str:
        """Get the prefix that prompts the model to respond."""
        return "<start_of_turn>model\n"

    def get_turn_separator(self) -> str:
        """Get the turn separator for smart truncation."""
        return "<end_of_turn>"


class Llama3Template(PromptTemplate):
    """
    Prompt template for Llama 3 models.

    Format:
        <|begin_of_text|><|start_header_id|>user<|end_header_id|>
        {user message}<|eot_id|>
        <|start_header_id|>assistant<|end_header_id|>
        {assistant message}<|eot_id|>
    """

    def format_user_message(self, message: str) -> str:
        """Format user message with Llama 3 special tokens."""
        return f"<|start_header_id|>user<|end_header_id|>\n{message}<|eot_id|>\n"

    def format_assistant_message(self, message: str) -> str:
        """Format assistant message with Llama 3 special tokens."""
        return f"<|start_header_id|>assistant<|end_header_id|>\n{message}<|eot_id|>\n"

    def get_assistant_prefix(self) -> str:
        """Get the prefix that prompts the model to respond."""
        return "<|start_header_id|>assistant<|end_header_id|>\n"

    def get_turn_separator(self) -> str:
        """Get the turn separator for smart truncation."""
        return "<|eot_id|>"


class MistralTemplate(PromptTemplate):
    """
    Prompt template for Mistral models.

    Format:
        [INST] {user message} [/INST]
        {assistant message}</s>
    """

    def format_user_message(self, message: str) -> str:
        """Format user message with Mistral special tokens."""
        return f"[INST] {message} [/INST]\n"

    def format_assistant_message(self, message: str) -> str:
        """Format assistant message with Mistral special tokens."""
        return f"{message}</s>\n"

    def get_assistant_prefix(self) -> str:
        """Get the prefix that prompts the model to respond."""
        return ""  # Mistral starts generating immediately after [/INST]

    def get_turn_separator(self) -> str:
        """Get the turn separator for smart truncation."""
        return "</s>"


class QwenTemplate(PromptTemplate):
    """
    Prompt template for Qwen models.

    Format:
        <|im_start|>user
        {user message}<|im_end|>
        <|im_start|>assistant
        {assistant message}<|im_end|>
    """

    def format_user_message(self, message: str) -> str:
        """Format user message with Qwen special tokens."""
        return f"<|im_start|>user\n{message}<|im_end|>\n"

    def format_assistant_message(self, message: str) -> str:
        """Format assistant message with Qwen special tokens."""
        return f"<|im_start|>assistant\n{message}<|im_end|>\n"

    def get_assistant_prefix(self) -> str:
        """Get the prefix that prompts the model to respond."""
        return "<|im_start|>assistant\n"

    def get_turn_separator(self) -> str:
        """Get the turn separator for smart truncation."""
        return "<|im_end|>"


class PlainTextTemplate(PromptTemplate):
    """
    Simple plain text template for base models or custom formatting.

    Format:
        User: {user message}
        Assistant: {assistant message}
    """

    def format_user_message(self, message: str) -> str:
        """Format user message as plain text."""
        return f"User: {message}\n"

    def format_assistant_message(self, message: str) -> str:
        """Format assistant message as plain text."""
        return f"Assistant: {message}\n"

    def get_assistant_prefix(self) -> str:
        """Get the prefix that prompts the model to respond."""
        return "Assistant: "

    def get_turn_separator(self) -> str:
        """Get the turn separator for smart truncation."""
        return "\n"


def get_template_for_model(model_id: str) -> PromptTemplate:
    """
    Get the appropriate prompt template for a given model.

    Args:
        model_id: HuggingFace model ID or name

    Returns:
        PromptTemplate instance for the model

    Examples:
        >>> get_template_for_model("google/gemma-3-4b-it")
        <Qwen3OmniTemplate>
        >>> get_template_for_model("meta-llama/Llama-3-8B-Instruct")
        <Llama3Template>
    """
    model_id_lower = model_id.lower()

    if "gemma" in model_id_lower:
        logger.info(f"Using Qwen3OmniTemplate for model: {model_id}")
        return Qwen3OmniTemplate()
    elif "llama-3" in model_id_lower or "llama3" in model_id_lower:
        logger.info(f"Using Llama3Template for model: {model_id}")
        return Llama3Template()
    elif "mistral" in model_id_lower:
        logger.info(f"Using MistralTemplate for model: {model_id}")
        return MistralTemplate()
    elif "qwen" in model_id_lower:
        logger.info(f"Using QwenTemplate for model: {model_id}")
        return QwenTemplate()
    else:
        logger.warning(f"No specific template found for model: {model_id}, using PlainTextTemplate")
        return PlainTextTemplate()
