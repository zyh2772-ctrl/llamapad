package main

import (
	"strings"
	"testing"
	"time"
)

func TestGenerateAutotuneCandidates(t *testing.T) {
	t.Parallel()

	candidates := generateAutotuneCandidates(defaultAutotuneProfile(), LaunchSpec{CacheTypeK: "f16"})
	if len(candidates) != 4 {
		t.Fatalf("candidates = %d", len(candidates))
	}
	if candidates[0].CtxSize != 32768 || candidates[3].CtxSize != 65536 {
		t.Fatalf("unexpected candidates: %+v", candidates)
	}
	if candidates[1].CacheTypeV != "q8_0" {
		t.Fatalf("candidate[1] = %+v", candidates[1])
	}
	if candidates[0].NGL != "" || candidates[0].Parallel != "" {
		t.Fatalf("expected empty passthrough values by default: %+v", candidates[0])
	}
}

func TestGenerateAutotuneCandidatesCarriesBaseValues(t *testing.T) {
	t.Parallel()

	candidates := generateAutotuneCandidates(defaultAutotuneProfile(), LaunchSpec{CacheTypeK: "f16", NGL: "60", Parallel: "1", BatchSize: "2048", UBatchSize: "512"})
	if candidates[0].NGL != "60" || candidates[0].Parallel != "1" || candidates[0].BatchSize != "2048" || candidates[0].UBatchSize != "512" {
		t.Fatalf("candidate = %+v", candidates[0])
	}
}

func TestGenerateAutotuneCandidatesLongContext(t *testing.T) {
	t.Parallel()

	candidates := generateAutotuneCandidates(longContextAutotuneProfile(), LaunchSpec{CacheTypeK: "f16"})
	if len(candidates) != 4 {
		t.Fatalf("candidates = %d", len(candidates))
	}
	if candidates[0].CtxSize != 65536 || candidates[2].CtxSize != 131072 {
		t.Fatalf("unexpected candidates: %+v", candidates)
	}
}

func TestApplyAutotuneCandidate(t *testing.T) {
	t.Parallel()

	base := LaunchSpec{CtxSize: 16384, CacheTypeK: "f16", CacheTypeV: "f16", Parallel: "1"}
	updated := applyAutotuneCandidate(base, autotuneCandidate{CtxSize: 65536, NGL: "60", Parallel: "2", BatchSize: "2048", UBatchSize: "512", CacheTypeK: "f16", CacheTypeV: "q8_0"})
	if updated.CtxSize != 65536 || updated.CacheTypeV != "q8_0" {
		t.Fatalf("updated = %+v", updated)
	}
	if updated.Parallel != "2" || updated.BatchSize != "2048" || updated.UBatchSize != "512" || updated.NGL != "60" {
		t.Fatalf("fields not applied: %+v", updated)
	}
}

func TestScoreAutotuneResultPrefersSuccessfulGPUFullOffload(t *testing.T) {
	t.Parallel()

	ok := autotuneRunResult{
		LaunchSucceeded:    true,
		HealthSucceeded:    true,
		BenchmarkSucceeded: true,
		Benchmark:          benchmarkMeasurement{PPDuration: 100000000, TGDuration: 800000000, TokensPerSecond: 70},
		Validation:         runtimeValidation{MetalEnabled: true, FitSucceeded: true, GPULayersOffloaded: 41, GPULayersTotal: 41},
	}
	bad := autotuneRunResult{
		LaunchSucceeded:    true,
		HealthSucceeded:    true,
		BenchmarkSucceeded: true,
		Benchmark:          benchmarkMeasurement{PPDuration: 100000000, TGDuration: 800000000, TokensPerSecond: 70},
		Validation:         runtimeValidation{PartialOffload: true, StartupFailed: true},
	}
	if scoreAutotuneResult(ok) <= scoreAutotuneResult(bad) {
		t.Fatalf("ok=%f bad=%f", scoreAutotuneResult(ok), scoreAutotuneResult(bad))
	}
}

func TestRankAutotuneResults(t *testing.T) {
	t.Parallel()

	ranked := rankAutotuneResults([]autotuneRunResult{
		{Candidate: autotuneCandidate{ID: "slow"}, LaunchSucceeded: true, HealthSucceeded: true, BenchmarkSucceeded: true, Benchmark: benchmarkMeasurement{PPDuration: 200000000, TGDuration: 900000000, TokensPerSecond: 60}, Validation: runtimeValidation{MetalEnabled: true, FitSucceeded: true, GPULayersOffloaded: 41, GPULayersTotal: 41}},
		{Candidate: autotuneCandidate{ID: "fast"}, LaunchSucceeded: true, HealthSucceeded: true, BenchmarkSucceeded: true, Benchmark: benchmarkMeasurement{PPDuration: 100000000, TGDuration: 800000000, TokensPerSecond: 75}, Validation: runtimeValidation{MetalEnabled: true, FitSucceeded: true, GPULayersOffloaded: 41, GPULayersTotal: 41}},
	})
	if ranked[0].Candidate.ID != "fast" || ranked[0].Rank != 1 {
		t.Fatalf("ranked = %+v", ranked)
	}
}

func TestAutotuneProfileForBenchmarkPreset(t *testing.T) {
	t.Parallel()

	if got := autotuneProfileForBenchmarkPreset(benchmarkPreset{Key: "long-context"}).Key; got != "long-context" {
		t.Fatalf("profile = %q", got)
	}
	if got := autotuneProfileForBenchmarkPreset(benchmarkPreset{Key: "single-best"}).Key; got != "single-best" {
		t.Fatalf("profile = %q", got)
	}
}

func TestBestAutotuneResultAndDescription(t *testing.T) {
	t.Parallel()

	best, ok := bestAutotuneResult([]autotuneRunResult{{
		Candidate:          autotuneCandidate{ID: "best", CtxSize: 32768, CacheTypeK: "f16", CacheTypeV: "f16"},
		LaunchSucceeded:    true,
		HealthSucceeded:    true,
		BenchmarkSucceeded: true,
		Benchmark:          benchmarkMeasurement{PPDuration: 100000000, TGDuration: 800000000, TokensPerSecond: 70},
		Validation:         runtimeValidation{MetalEnabled: true, FitSucceeded: true, GPULayersOffloaded: 41, GPULayersTotal: 41},
	}})
	if !ok || best.Candidate.ID != "best" {
		t.Fatalf("best = %+v ok=%v", best, ok)
	}
	description := describeAutotuneRecommendation(best)
	if !strings.Contains(description, "推荐配置：ctx=32768") || !strings.Contains(description, "TPS 70.0 tok/s") || !strings.Contains(description, "ngl=") {
		t.Fatalf("description = %q", description)
	}
}

func TestRecommendationFromRunResult(t *testing.T) {
	t.Parallel()

	recommendation := recommendationFromRunResult("/tmp/model.gguf", "single-best", autotuneRunResult{
		Candidate:          autotuneCandidate{ID: "best", CtxSize: 32768, CacheTypeK: "f16", CacheTypeV: "f16"},
		LaunchSucceeded:    true,
		HealthSucceeded:    true,
		BenchmarkSucceeded: true,
		Benchmark:          benchmarkMeasurement{PPDuration: 100 * time.Millisecond, TGDuration: 800 * time.Millisecond, TokensPerSecond: 70},
	}, time.Date(2026, 4, 18, 20, 0, 0, 0, time.UTC))
	if recommendation.ModelPath != "/tmp/model.gguf" || recommendation.ProfileKey != "single-best" {
		t.Fatalf("recommendation = %+v", recommendation)
	}
	if !strings.Contains(recommendation.Summary, "推荐配置：ctx=32768") {
		t.Fatalf("summary = %q", recommendation.Summary)
	}
}
