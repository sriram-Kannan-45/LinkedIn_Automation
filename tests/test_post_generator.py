"""Unit tests for linkedin_agent.post_generator."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from groq import GroqError

from linkedin_agent.post_generator import (
    PostGenerationError,
    PostValidationError,
    generate_linkedin_post,
    validate_generated_post,
)
from linkedin_agent.rss_collector import NewsArticle


def _sample_article(url: str = "https://example.com/agentic-rag") -> NewsArticle:
    return NewsArticle(
        title="Enterprise Teams Adopt Agentic RAG Pipelines for Faster Automation",
        url=url,
        source="TechCrunch AI",
        published_at=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc),
        summary="New patterns combine tool-calling agents with verifiable enterprise retrieval.",
        matched_keywords=("agentic", "rag", "automation"),
        relevance_score=11,
    )


def _mock_groq_response(payload: dict[str, object] | str) -> object:
    content = payload if isinstance(payload, str) else json.dumps(payload)
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


class PostGeneratorTests(unittest.TestCase):
    def test_validate_generated_post_sanitizes_markdown_and_keeps_source_url(self) -> None:
        raw_post = (
            "## Agentic RAG Is Moving Into Production\n\n"
            "**Enterprise AI teams** are shifting from static chatbots to verifiable multi-step "
            "workflows that pair tool execution with retrieval grounding. That change improves auditability "
            "and reduces operational error rates across engineering teams.\n\n"
            "How is your team evaluating agent reliability in production?\n\n"
            "Source: https://example.com/agentic-rag\n\n"
            "#AI #AgenticAI #RAG"
        )
        result = validate_generated_post(
            raw_post,
            "Minimalist isometric 3D dark slate and cyan editorial tech illustration of connected neural nodes, no dark borders",
            "https://example.com/agentic-rag?utm_source=rss",
            model_used="openai/gpt-oss-120b",
            poster_headline="Enterprise Agentic RAG Moves Into Production",
            brand_name="",
            article_title="OpenAI Enterprise Agentic RAG Release",
            article_source="TechCrunch AI",
        )
        self.assertNotIn("**", result.post_text)
        self.assertNotIn("## ", result.post_text)
        self.assertIn("https://example.com/agentic-rag", result.post_text)
        self.assertEqual(result.hashtags, ("#OpenAI", "#AI", "#AgenticAI", "#RAG"))
        self.assertNotIn("dark", result.image_prompt.lower())
        self.assertEqual(result.brand_name, "OpenAI")
        self.assertEqual(result.poster_headline, "Enterprise Agentic RAG Moves Into Production")

    def test_validate_generated_post_appends_missing_url_and_rejects_foreign_urls(self) -> None:
        body_without_url = (
            "Enterprise engineering teams are adopting agentic retrieval architectures to automate "
            "complex document workflows with better citation tracking and predictable latency across "
            "production environments.\n\n"
            "What guardrails matter most in your stack?\n\n#AI #LLM #Automation"
        )
        result = validate_generated_post(
            body_without_url,
            "Clean modern vector editorial illustration showing automated workflow pipelines in blue and white",
            "https://example.com/agentic-rag",
            model_used="openai/gpt-oss-120b",
            raw_hashtags=["#AI", "LLM"],
        )
        self.assertIn("Source: https://example.com/agentic-rag", result.post_text)
        self.assertIn("#AI #LLM", result.post_text)

        with self.assertRaises(PostValidationError):
            validate_generated_post(
                body_without_url + "\n\nSource: https://fake-hallucinated.example.org/other",
                "Clean modern vector editorial illustration showing automated workflow pipelines",
                "https://example.com/agentic-rag",
                model_used="openai/gpt-oss-120b",
            )

    def test_validate_generated_post_filters_filler_hashtags_and_normalizes_footer_spacing(self) -> None:
        tight_post = (
            "NVIDIA introduced new Tensor FLOP utilization metrics for large-scale GPU training.\n\n"
            "Engineers can benchmark model and hardware efficiency consistently across clusters.\n"
            "Source: https://developer.nvidia.com/blog/gpu-metrics\n"
            "#Productivity #TechInnovation #GPU"
        )
        result = validate_generated_post(
            tight_post,
            "Bright white editorial illustration of a modern GPU silicon module",
            "https://developer.nvidia.com/blog/gpu-metrics",
            model_used="openai/gpt-oss-120b",
            article_title="Measure GPU Efficiency with NVIDIA",
            article_source="NVIDIA Developer Blog",
            matched_keywords=("nvidia", "gpu", "llm"),
        )
        self.assertNotIn("#Productivity", result.post_text)
        self.assertNotIn("#TechInnovation", result.post_text)
        self.assertIn("#NVIDIA", result.hashtags)
        self.assertIn("#GPU", result.hashtags)
        self.assertIn("#LLM", result.hashtags)
        self.assertIn("\n\nSource: https://developer.nvidia.com/blog/gpu-metrics\n\n#", result.post_text)

    def test_validate_generated_post_rejects_placeholders_refusals_and_bad_lengths(self) -> None:
        valid_img = "Modern editorial illustration of AI systems in deep navy and amber lighting"
        url = "https://example.com/agentic-rag"

        with self.assertRaises(PostValidationError):
            validate_generated_post(
                "Too short\nSource: " + url,
                valid_img,
                url,
                model_used="m",
            )

        with self.assertRaises(PostValidationError):
            validate_generated_post(
                ("Enterprise AI update with [insert link] and details " * 8) + url,
                valid_img,
                url,
                model_used="m",
            )

        with self.assertRaises(PostValidationError):
            validate_generated_post(
                ("As an AI, I cannot verify this breaking report. " * 6) + url,
                valid_img,
                url,
                model_used="m",
            )

        with self.assertRaises(PostValidationError):
            validate_generated_post(
                ("Valid long post paragraph about enterprise AI engineering. " * 6) + url,
                "Too short",
                url,
                model_used="m",
            )

    def test_generate_linkedin_post_falls_back_on_primary_model_error(self) -> None:
        valid_payload = {
            "post_text": (
                "Agentic RAG is becoming the baseline pattern for enterprise AI automation.\n\n"
                "- Teams pair deterministic retrieval with tool-calling agents\n"
                "- Stronger grounding reduces hallucinations in production workflows\n\n"
                "Where are you seeing the biggest reliability gains with AI agents?\n\n"
                "Source: https://example.com/agentic-rag\n\n"
                "#AI #AgenticAI #RAG"
            ),
            "image_prompt": "Sleek editorial isometric tech illustration of glowing modular data blocks and pathways",
            "hashtags": ["#AI", "#AgenticAI", "#RAG"],
        }

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            GroqError("Rate limit exceeded"),
            _mock_groq_response(valid_payload),
        ]

        result = generate_linkedin_post(
            _sample_article(),
            client=mock_client,
            model="openai/gpt-oss-120b",
            fallback_models=("openai/gpt-oss-20b",),
        )
        self.assertEqual(result.model_used, "openai/gpt-oss-20b")
        self.assertIn("https://example.com/agentic-rag", result.post_text)

    @patch("linkedin_agent.post_generator.verify_article_url", return_value=False)
    def test_generate_linkedin_post_blocks_when_source_url_fails_verification(
        self, mock_verify: MagicMock
    ) -> None:
        mock_client = MagicMock()
        with self.assertRaises(PostValidationError):
            generate_linkedin_post(
                _sample_article(),
                client=mock_client,
                verify_source_url=True,
            )
        mock_verify.assert_called_once()
        mock_client.chat.completions.create.assert_not_called()

    @patch("linkedin_agent.post_generator.load_dotenv")
    def test_missing_api_key_raises_clear_error(self, _mock_dotenv: MagicMock) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with self.assertRaises(PostGenerationError):
                generate_linkedin_post(_sample_article())


if __name__ == "__main__":
    unittest.main()
