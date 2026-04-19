package main

import "testing"

func TestFormatModelNameHFCachePath(t *testing.T) {
	t.Parallel()

	path := "/Users/test/.cache/huggingface/hub/models--Abiray--gemma-4/model.gguf"
	baseDir := "/Users/test/.cache/huggingface/hub"
	got := formatModelName(path, baseDir)
	if got != "model" {
		t.Fatalf("display = %q", got)
	}
}

func TestFormatModelNameLMStudioPathUsesPublisherAndStem(t *testing.T) {
	t.Parallel()

	path := "/Users/test/.lmstudio/models/Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF/Qwen3.5-27B.Q8_0.gguf"
	baseDir := "/Users/test/.lmstudio/models"
	got := formatModelName(path, baseDir)
	if got != "Qwen3.5-27B" {
		t.Fatalf("display = %q", got)
	}
}

func TestNormalizeDisplayNameLeadingDashRemoved(t *testing.T) {
	t.Parallel()

	got := normalizeDisplayName("-model")
	if got != "model" {
		t.Fatalf("display = %q", got)
	}
}

func TestNormalizeDisplayNameTrailingDashTrimmed(t *testing.T) {
	t.Parallel()

	got := normalizeDisplayName("foo-")
	if got != "foo" {
		t.Fatalf("display = %q", got)
	}
}

func TestNormalizeDisplayNameCollapsesSpaces(t *testing.T) {
	t.Parallel()

	got := normalizeDisplayName("  model  ")
	if got != "model" {
		t.Fatalf("display = %q", got)
	}
}

func TestCleanDisplaySegmentTrimsPunctuation(t *testing.T) {
	t.Parallel()

	got := cleanDisplaySegment("-.Qwen3.5-27B.Q8_0-")
	if got != "Qwen3.5-27B.Q8_0" {
		t.Fatalf("segment = %q", got)
	}
}

func TestNormalizeDisplayNameRemovesQuantSuffixes(t *testing.T) {
	t.Parallel()

	tests := []struct {
		input string
		want  string
	}{
		{"Qwen3.5-27B.Q8_0", "Qwen3.5-27B"},
		{"Qwen3.5-27B.Q5_K_M", "Qwen3.5-27B"},
		{"gemma-4-31B-it-Claude-Opus-Distill.q6_k", "gemma-4-31B-it-Claude-Opus-Distill"},
		{"Qwen3.5-40B-Claude-4.6-Opus-Deckard-Heretic-Uncensored-Thinking.i1-Q6_K", "Qwen3.5-40B-Claude-4.6-Opus-Deckard-Heretic-Uncensored-Thinking"},
		{"Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q6_K_P", "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive"},
	}

	for _, tt := range tests {
		if got := normalizeDisplayName(tt.input); got != tt.want {
			t.Fatalf("normalizeDisplayName(%q) = %q; want %q", tt.input, got, tt.want)
		}
	}
}
