package main

import (
	"fmt"
	"sort"
	"strings"
	"time"
)

type autotuneProfile struct {
	Key                string
	Name               string
	Description        string
	BenchmarkPresetKey string
}

type autotuneCandidate struct {
	ID         string
	CtxSize    int
	NGL        string
	Parallel   string
	BatchSize  string
	UBatchSize string
	CacheTypeK string
	CacheTypeV string
}

type autotuneRunResult struct {
	Candidate          autotuneCandidate
	LaunchSucceeded    bool
	HealthSucceeded    bool
	BenchmarkSucceeded bool
	Benchmark          benchmarkMeasurement
	Validation         runtimeValidation
	Score              float64
	Rank               int
	FailureReason      string
}

type autotuneRecommendation struct {
	ModelPath   string
	ProfileKey  string
	ProfileName string
	Candidate   autotuneCandidate
	Summary     string
	UpdatedAt   time.Time
}

type autotuneSession struct {
	ProfileKey       string
	ProfileName      string
	ModelPath        string
	Status           string
	CandidateIndex   int
	Candidates       []autotuneCandidate
	Results          []autotuneRunResult
	ActiveInstanceID int
	BestCandidateID  string
}

func defaultAutotuneProfile() autotuneProfile {
	return autotuneProfile{
		Key:                "single-best",
		Name:               "单请求最优",
		Description:        "优先比较 PP / TG / TPS 的单请求场景",
		BenchmarkPresetKey: "single-best",
	}
}

func longContextAutotuneProfile() autotuneProfile {
	return autotuneProfile{
		Key:                "long-context",
		Name:               "长上下文",
		Description:        "优先比较长上下文下的稳定性、PP/TG 与 KV 策略",
		BenchmarkPresetKey: "long-context",
	}
}

func autotuneProfileForBenchmarkPreset(preset benchmarkPreset) autotuneProfile {
	switch preset.Key {
	case "long-context":
		return longContextAutotuneProfile()
	default:
		return defaultAutotuneProfile()
	}
}

func generateAutotuneCandidates(profile autotuneProfile, base LaunchSpec) []autotuneCandidate {
	cacheK := strings.TrimSpace(base.CacheTypeK)
	if cacheK == "" {
		cacheK = "f16"
	}
	ngl := strings.TrimSpace(base.NGL)
	parallel := strings.TrimSpace(base.Parallel)
	batchSize := strings.TrimSpace(base.BatchSize)
	ubatchSize := strings.TrimSpace(base.UBatchSize)
	switch profile.Key {
	case "long-context":
		return []autotuneCandidate{
			{ID: "ctx65536-vf16", CtxSize: 65536, NGL: ngl, Parallel: parallel, BatchSize: batchSize, UBatchSize: ubatchSize, CacheTypeK: cacheK, CacheTypeV: "f16"},
			{ID: "ctx65536-vq8_0", CtxSize: 65536, NGL: ngl, Parallel: parallel, BatchSize: batchSize, UBatchSize: ubatchSize, CacheTypeK: cacheK, CacheTypeV: "q8_0"},
			{ID: "ctx131072-vf16", CtxSize: 131072, NGL: ngl, Parallel: parallel, BatchSize: batchSize, UBatchSize: ubatchSize, CacheTypeK: cacheK, CacheTypeV: "f16"},
			{ID: "ctx131072-vq8_0", CtxSize: 131072, NGL: ngl, Parallel: parallel, BatchSize: batchSize, UBatchSize: ubatchSize, CacheTypeK: cacheK, CacheTypeV: "q8_0"},
		}
	default:
		return []autotuneCandidate{
			{ID: "ctx32768-vf16", CtxSize: 32768, NGL: ngl, Parallel: parallel, BatchSize: batchSize, UBatchSize: ubatchSize, CacheTypeK: cacheK, CacheTypeV: "f16"},
			{ID: "ctx32768-vq8_0", CtxSize: 32768, NGL: ngl, Parallel: parallel, BatchSize: batchSize, UBatchSize: ubatchSize, CacheTypeK: cacheK, CacheTypeV: "q8_0"},
			{ID: "ctx65536-vf16", CtxSize: 65536, NGL: ngl, Parallel: parallel, BatchSize: batchSize, UBatchSize: ubatchSize, CacheTypeK: cacheK, CacheTypeV: "f16"},
			{ID: "ctx65536-vq8_0", CtxSize: 65536, NGL: ngl, Parallel: parallel, BatchSize: batchSize, UBatchSize: ubatchSize, CacheTypeK: cacheK, CacheTypeV: "q8_0"},
		}
	}
}

func applyAutotuneCandidate(base LaunchSpec, c autotuneCandidate) LaunchSpec {
	base.CtxSize = c.CtxSize
	base.NGL = c.NGL
	base.Parallel = c.Parallel
	base.BatchSize = c.BatchSize
	base.UBatchSize = c.UBatchSize
	base.CacheTypeK = c.CacheTypeK
	base.CacheTypeV = c.CacheTypeV
	return base
}

func scoreAutotuneResult(r autotuneRunResult) float64 {
	if !r.LaunchSucceeded || !r.HealthSucceeded || !r.BenchmarkSucceeded {
		return -1e9
	}
	score := 0.0
	if r.Validation.MetalEnabled {
		score += 100
	}
	if r.Validation.FitSucceeded {
		score += 100
	}
	if r.Validation.GPULayersTotal > 0 && r.Validation.GPULayersOffloaded == r.Validation.GPULayersTotal {
		score += 200
	}
	if r.Validation.PartialOffload {
		score -= 500
	}
	if r.Validation.CPUFallbackDetected || r.Validation.StartupFailed {
		score -= 1000
	}
	if r.Validation.FreeMiB > 0 && r.Validation.ProjectedMiB > 0 {
		score -= (float64(r.Validation.ProjectedMiB) / float64(r.Validation.FreeMiB)) * 100
	}
	score += r.Benchmark.TokensPerSecond * 10
	score -= r.Benchmark.PPDuration.Seconds() * 100
	score -= r.Benchmark.TGDuration.Seconds() * 10
	return score
}

func rankAutotuneResults(results []autotuneRunResult) []autotuneRunResult {
	ranked := append([]autotuneRunResult(nil), results...)
	for i := range ranked {
		ranked[i].Score = scoreAutotuneResult(ranked[i])
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].Score == ranked[j].Score {
			return ranked[i].Candidate.ID < ranked[j].Candidate.ID
		}
		return ranked[i].Score > ranked[j].Score
	})
	for i := range ranked {
		ranked[i].Rank = i + 1
	}
	return ranked
}

func summarizeAutotuneResult(r autotuneRunResult) string {
	status := "失败"
	if r.LaunchSucceeded && r.HealthSucceeded && r.BenchmarkSucceeded {
		status = fmt.Sprintf("PP %.2fs / TG %.2fs / TPS %.1f tok/s", r.Benchmark.PPDuration.Seconds(), r.Benchmark.TGDuration.Seconds(), r.Benchmark.TokensPerSecond)
	}
	return fmt.Sprintf("ctx=%d ngl=%s parallel=%s batch=%s ubatch=%s cache-k=%s cache-v=%s | %s | score=%.1f", r.Candidate.CtxSize, fallbackBenchmarkValue(r.Candidate.NGL), fallbackBenchmarkValue(r.Candidate.Parallel), fallbackBenchmarkValue(r.Candidate.BatchSize), fallbackBenchmarkValue(r.Candidate.UBatchSize), fallbackBenchmarkValue(r.Candidate.CacheTypeK), fallbackBenchmarkValue(r.Candidate.CacheTypeV), status, r.Score)
}

func bestAutotuneResult(results []autotuneRunResult) (autotuneRunResult, bool) {
	ranked := rankAutotuneResults(results)
	if len(ranked) == 0 {
		return autotuneRunResult{}, false
	}
	return ranked[0], true
}

func describeAutotuneRecommendation(r autotuneRunResult) string {
	if !r.LaunchSucceeded || !r.HealthSucceeded || !r.BenchmarkSucceeded {
		return "当前没有可应用的自动调优推荐"
	}
	return fmt.Sprintf("推荐配置：ctx=%d ngl=%s parallel=%s batch=%s ubatch=%s cache-k=%s cache-v=%s（PP %.2fs / TG %.2fs / TPS %.1f tok/s）", r.Candidate.CtxSize, fallbackBenchmarkValue(r.Candidate.NGL), fallbackBenchmarkValue(r.Candidate.Parallel), fallbackBenchmarkValue(r.Candidate.BatchSize), fallbackBenchmarkValue(r.Candidate.UBatchSize), fallbackBenchmarkValue(r.Candidate.CacheTypeK), fallbackBenchmarkValue(r.Candidate.CacheTypeV), r.Benchmark.PPDuration.Seconds(), r.Benchmark.TGDuration.Seconds(), r.Benchmark.TokensPerSecond)
}

func autotuneRecommendationKey(modelPath, profileKey string) string {
	return strings.TrimSpace(modelPath) + "::" + strings.TrimSpace(profileKey)
}

func recommendationFromRunResult(modelPath, profileKey string, result autotuneRunResult, now time.Time) autotuneRecommendation {
	return autotuneRecommendation{
		ModelPath:   modelPath,
		ProfileKey:  profileKey,
		ProfileName: strings.TrimSpace(profileKey),
		Candidate:   result.Candidate,
		Summary:     describeAutotuneRecommendation(result),
		UpdatedAt:   now,
	}
}
