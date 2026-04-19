package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestMeasureTokensPerSecondIncludesStructuredTiming(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: {\"usage\":{\"completion_tokens\":10}}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer server.Close()

	result, err := measureTokensPerSecond(server.Client(), server.URL, "gemma-3-27b-it")
	if err != nil {
		t.Fatalf("measure tokens: %v", err)
	}
	if result.StartedAt.IsZero() {
		t.Fatal("expected StartedAt to be set")
	}
	if result.FinishedAt.IsZero() {
		t.Fatal("expected FinishedAt to be set")
	}
	if result.FinishedAt.Before(result.StartedAt) {
		t.Fatalf("FinishedAt %v before StartedAt %v", result.FinishedAt, result.StartedAt)
	}
	if result.PPDuration <= 0 {
		t.Fatalf("pp duration = %v", result.PPDuration)
	}
	if result.TGDuration <= 0 {
		t.Fatalf("tg duration = %v", result.TGDuration)
	}
	if result.Total < result.TGDuration {
		t.Fatalf("total %v should be >= tg duration %v", result.Total, result.TGDuration)
	}
}

func TestFormatBenchmarkStatusZeroTPS(t *testing.T) {
	t.Parallel()

	status := formatBenchmarkStatus(benchmarkMeasurement{ColdStart: time.Second, PPDuration: 2 * time.Second, TGDuration: 3 * time.Second})
	if !strings.Contains(status, "token数未知") {
		t.Fatalf("status = %q", status)
	}
	if !strings.Contains(status, "PP 2.00s") || !strings.Contains(status, "TG 3.00s") {
		t.Fatalf("status = %q", status)
	}
}

func TestBenchmarkConfigSummary(t *testing.T) {
	t.Parallel()

	summary := (benchmarkRunConfig{
		TemplateName: "单请求最优",
		CtxSize:      32768,
		NGL:          "99",
		Parallel:     "2",
		BatchSize:    "2048",
		UBatchSize:   "512",
		Threads:      "8",
		ThreadsBatch: "8",
		CacheTypeK:   "f16",
		CacheTypeV:   "q8_0",
		FlashAttn:    true,
	}).summary()

	for _, want := range []string{"template=单请求最优", "ctx=32768", "ngl=99", "parallel=2", "batch=2048", "ubatch=512", "threads=8", "threads-batch=8", "cache-k=f16", "cache-v=q8_0", "fa=on"} {
		if !strings.Contains(summary, want) {
			t.Fatalf("summary %q missing %q", summary, want)
		}
	}
}

func TestBenchmarkPresetAtAndCycle(t *testing.T) {
	t.Parallel()

	if got := benchmarkPresetAt(0).Key; got != "single-best" {
		t.Fatalf("preset[0] = %q", got)
	}
	if got := benchmarkPresetAt(999).Key; got != benchmarkPresets[len(benchmarkPresets)-1].Key {
		t.Fatalf("preset[last] = %q", got)
	}
	if got := cycleBenchmarkPresetIndex(0, -1); got != len(benchmarkPresets)-1 {
		t.Fatalf("cycle backward = %d", got)
	}
	if got := cycleBenchmarkPresetIndex(len(benchmarkPresets)-1, 1); got != 0 {
		t.Fatalf("cycle forward = %d", got)
	}
}

func TestBenchmarkRequestBodyForPresetUsesPromptAndMaxTokens(t *testing.T) {
	t.Parallel()

	body := string(benchmarkRequestBodyForPreset("gemma-3-27b-it", benchmarkPreset{
		Prompt:    "Benchmark preset prompt",
		MaxTokens: 128,
	}))
	for _, want := range []string{`"model":"gemma-3-27b-it"`, `"content":"Benchmark preset prompt"`, `"max_tokens":128`} {
		if !strings.Contains(body, want) {
			t.Fatalf("body %q missing %q", body, want)
		}
	}
}

func TestMeasureTokensPerSecondWithConcurrentPreset(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: {\"usage\":{\"completion_tokens\":5}}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer server.Close()

	preset := benchmarkPreset{Key: "multi-concurrency", Name: "多并发", Prompt: "hi", MaxTokens: 32, Concurrency: 3}
	result, err := measureTokensPerSecondWithPreset(server.Client(), server.URL, "gemma-3-27b-it", preset)
	if err != nil {
		t.Fatalf("measure tokens with preset: %v", err)
	}
	if result.TemplateName != "多并发" {
		t.Fatalf("template name = %q", result.TemplateName)
	}
	if result.CompletionTokens != 15 {
		t.Fatalf("completion tokens = %d", result.CompletionTokens)
	}
	if result.TokensPerSecond <= 0 {
		t.Fatalf("tps = %f", result.TokensPerSecond)
	}
}

func TestAppendBenchmarkSummaryIncludesConfigSummary(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.instances = []managedInstance{
		{ID: 1, DisplayName: "Model A"},
		{ID: 2, DisplayName: "Model B"},
	}
	m.benchmarkResults[1] = benchmarkMeasurement{
		ColdStart:       time.Second,
		PPDuration:      2 * time.Second,
		TGDuration:      4 * time.Second,
		TokensPerSecond: 10,
		TemplateName:    "单请求最优",
		Config:          benchmarkRunConfig{TemplateName: "单请求最优", CtxSize: 8192, BatchSize: "1024"},
	}
	m.benchmarkResults[2] = benchmarkMeasurement{
		ColdStart:       2 * time.Second,
		PPDuration:      3 * time.Second,
		TGDuration:      5 * time.Second,
		TokensPerSecond: 20,
		TemplateName:    "长上下文",
		Config:          benchmarkRunConfig{TemplateName: "长上下文", CtxSize: 16384, BatchSize: "2048", FlashAttn: true},
	}

	m.appendBenchmarkSummary()
	joined := strings.Join(m.logLines, "\n")
	if !strings.Contains(joined, "模板 长上下文") {
		t.Fatalf("summary = %q", joined)
	}
	if !strings.Contains(joined, "参数：template=长上下文 | ctx=16384") {
		t.Fatalf("summary = %q", joined)
	}
	if !strings.Contains(joined, "fa=on") {
		t.Fatalf("summary = %q", joined)
	}
}

func TestSelectedBenchmarkDetailsViewIncludesStructuredFields(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.instances = []managedInstance{{ID: 1, DisplayName: "Model A", Benchmark: "测速完成"}}
	m.selectedInstance = 0
	m.benchmarkResults[1] = benchmarkMeasurement{
		StartedAt:        time.Date(2026, 4, 17, 10, 0, 0, 0, time.UTC),
		FinishedAt:       time.Date(2026, 4, 17, 10, 0, 5, 0, time.UTC),
		TemplateName:     "KV cache 对比",
		ColdStart:        time.Second,
		PPDuration:       2 * time.Second,
		TGDuration:       3 * time.Second,
		Total:            5 * time.Second,
		CompletionTokens: 42,
		TokensPerSecond:  14,
		Config:           benchmarkRunConfig{TemplateName: "KV cache 对比", CtxSize: 16384, BatchSize: "2048", FlashAttn: true},
	}

	view := m.selectedBenchmarkDetailsView()
	for _, want := range []string{"测速详情", "实例#1 Model A", "模板: KV cache 对比", "开始: 2026-04-17 10:00:00", "结束: 2026-04-17 10:00:05", "冷启动: 1.00s | PP: 2.00s | TG: 3.00s | 总耗时: 5.00s", "生成 token: 42 | TPS: 14.0 tok/s", "参数: template=KV cache 对比 | ctx=16384", "fa=on"} {
		if !strings.Contains(view, want) {
			t.Fatalf("view %q missing %q", view, want)
		}
	}
}

func TestSelectedBenchmarkDetailsViewShowsPendingHintWithoutStructuredResult(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.instances = []managedInstance{{ID: 1, DisplayName: "Model A", Benchmark: "测速中"}}
	m.selectedInstance = 0

	view := m.selectedBenchmarkDetailsView()
	if !strings.Contains(view, "暂无结构化测速结果") {
		t.Fatalf("view = %q", view)
	}
}

func TestBenchmarkResultsForExportSortsByTPS(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, 4, 17, 12, 0, 0, 0, time.UTC)
	instances := []managedInstance{
		{ID: 1, DisplayName: "Model A", Host: "127.0.0.1", Port: "11434", Benchmark: "测速完成", ModelPath: "/tmp/a.gguf"},
		{ID: 2, DisplayName: "Model B", Host: "127.0.0.1", Port: "11435", Benchmark: "测速完成", ModelPath: "/tmp/b.gguf", BackendModelID: "model-b"},
	}
	results := map[int]benchmarkMeasurement{
		1: {TokensPerSecond: 10, Config: benchmarkRunConfig{CtxSize: 8192}},
		2: {TokensPerSecond: 20, Config: benchmarkRunConfig{CtxSize: 16384}},
	}

	records := benchmarkResultsForExport(results, instances, now)
	if len(records) != 2 {
		t.Fatalf("records = %d", len(records))
	}
	if records[0].InstanceID != 2 || records[1].InstanceID != 1 {
		t.Fatalf("unexpected order: %+v", records)
	}
	if records[0].PrimaryModelID != "model-b" {
		t.Fatalf("primary model id = %q", records[0].PrimaryModelID)
	}
}

func TestExportBenchmarkResultsWritesJSONAndCSV(t *testing.T) {
	root := t.TempDir()
	t.Setenv("HOME", root)
	now := time.Date(2026, 4, 17, 12, 0, 0, 0, time.UTC)
	instances := []managedInstance{{
		ID:          1,
		DisplayName: "Model A",
		Host:        "127.0.0.1",
		Port:        "11434",
		Benchmark:   "测速完成",
		ModelPath:   "/tmp/a.gguf",
	}}
	results := map[int]benchmarkMeasurement{
		1: {
			StartedAt:        time.Date(2026, 4, 17, 11, 59, 0, 0, time.UTC),
			FinishedAt:       time.Date(2026, 4, 17, 12, 0, 0, 0, time.UTC),
			ColdStart:        time.Second,
			PPDuration:       2 * time.Second,
			TGDuration:       3 * time.Second,
			Total:            5 * time.Second,
			CompletionTokens: 42,
			TokensPerSecond:  14,
			Config:           benchmarkRunConfig{CtxSize: 16384, BatchSize: "2048", FlashAttn: true},
		},
	}

	jsonPath, csvPath, err := exportBenchmarkResults(results, instances, now)
	if err != nil {
		t.Fatalf("export benchmark results: %v", err)
	}
	if filepath.Ext(jsonPath) != ".json" || filepath.Ext(csvPath) != ".csv" {
		t.Fatalf("jsonPath=%q csvPath=%q", jsonPath, csvPath)
	}
	jsonContent, err := os.ReadFile(jsonPath)
	if err != nil {
		t.Fatalf("read json: %v", err)
	}
	var records []benchmarkExportRecord
	if err := json.Unmarshal(jsonContent, &records); err != nil {
		t.Fatalf("unmarshal json: %v", err)
	}
	if len(records) != 1 || records[0].InstanceID != 1 || records[0].Config.CtxSize != 16384 {
		t.Fatalf("records = %+v", records)
	}
	csvContent, err := os.ReadFile(csvPath)
	if err != nil {
		t.Fatalf("read csv: %v", err)
	}
	joined := string(csvContent)
	for _, want := range []string{"instance_id", "display_name", "pp_seconds", "tg_seconds", "Model A", "16384", "true", "ctx=16384"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("csv %q missing %q", joined, want)
		}
	}
}

func TestExportBenchmarkResultsToLogWithoutResults(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.exportBenchmarkResultsToLog()
	if m.err != "当前没有可导出的测速结果" {
		t.Fatalf("err = %q", m.err)
	}
}

func TestExportBenchmarkResultsToLogAppendsPaths(t *testing.T) {
	root := t.TempDir()
	t.Setenv("HOME", root)

	m := initialModel()
	m.instances = []managedInstance{{
		ID:          1,
		DisplayName: "Model A",
		Host:        "127.0.0.1",
		Port:        "11434",
		Benchmark:   "测速完成",
		ModelPath:   "/tmp/a.gguf",
	}}
	m.benchmarkResults[1] = benchmarkMeasurement{
		StartedAt:        time.Date(2026, 4, 17, 11, 59, 0, 0, time.UTC),
		FinishedAt:       time.Date(2026, 4, 17, 12, 0, 0, 0, time.UTC),
		ColdStart:        time.Second,
		PPDuration:       2 * time.Second,
		TGDuration:       3 * time.Second,
		Total:            5 * time.Second,
		CompletionTokens: 42,
		TokensPerSecond:  14,
		Config:           benchmarkRunConfig{CtxSize: 16384, BatchSize: "2048", FlashAttn: true},
	}

	m.exportBenchmarkResultsToLog()
	joined := strings.Join(m.logLines, "\n")
	if !strings.Contains(joined, "导出测速结果(JSON)：") || !strings.Contains(joined, ".json") || !strings.Contains(joined, ".csv") {
		t.Fatalf("logLines = %q", joined)
	}
	if m.err != "" {
		t.Fatalf("err = %q", m.err)
	}
}

func TestMeasureTokensPerSecondReturnsBenchmarkErrorOnNonOKStatus(t *testing.T) {
	t.Parallel()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
		_, _ = io.WriteString(w, "upstream unavailable")
	}))
	defer server.Close()

	_, err := measureTokensPerSecond(server.Client(), server.URL, "gemma-3-27b-it")
	if err == nil {
		t.Fatal("expected error")
	}
	if !strings.Contains(err.Error(), "benchmark failed") || !strings.Contains(err.Error(), "502") {
		t.Fatalf("err = %v", err)
	}
}

func TestParseBenchmarkServerTimingLog(t *testing.T) {
	t.Parallel()

	content := strings.Join([]string{
		"slot print_timing: id  0 | task 0 | ",
		"prompt eval time =     101.53 ms /    22 tokens (    4.62 ms per token,   216.68 tokens per second)",
		"       eval time =     861.52 ms /    64 tokens (   13.46 ms per token,    74.29 tokens per second)",
		"      total time =     963.05 ms /    86 tokens",
	}, "\n")

	timing := parseBenchmarkServerTimingLog(content)
	if timing.Count != 1 {
		t.Fatalf("count = %d", timing.Count)
	}
	if timing.PP != 101*time.Millisecond+530*time.Microsecond {
		t.Fatalf("pp = %v", timing.PP)
	}
	if timing.TG != 861*time.Millisecond+520*time.Microsecond {
		t.Fatalf("tg = %v", timing.TG)
	}
	if timing.Total != 963*time.Millisecond+50*time.Microsecond {
		t.Fatalf("total = %v", timing.Total)
	}
}

func TestParseBenchmarkServerTimingLogWithPrefixedLines(t *testing.T) {
	t.Parallel()

	content := strings.Join([]string{
		"[实例#1 Model:11435] slot print_timing: id  0 | task 0 | ",
		"[实例#1 Model:11435] prompt eval time =     103.06 ms /    22 tokens (    4.68 ms per token,   213.46 tokens per second)",
		"[实例#1 Model:11435]        eval time =     873.46 ms /    64 tokens (   13.65 ms per token,    73.27 tokens per second)",
		"[实例#1 Model:11435]       total time =     976.52 ms /    86 tokens",
	}, "\n")

	timing := parseBenchmarkServerTimingLog(content)
	if timing.Count != 1 {
		t.Fatalf("count = %d", timing.Count)
	}
	if timing.PP != 103*time.Millisecond+60*time.Microsecond {
		t.Fatalf("pp = %v", timing.PP)
	}
	if timing.TG != 873*time.Millisecond+460*time.Microsecond {
		t.Fatalf("tg = %v", timing.TG)
	}
	if timing.Total != 976*time.Millisecond+520*time.Microsecond {
		t.Fatalf("total = %v", timing.Total)
	}
}

func TestParseBenchmarkServerTimingLogAggregatesMultipleRuns(t *testing.T) {
	t.Parallel()

	content := strings.Join([]string{
		"prompt eval time = 100.00 ms / 22 tokens",
		"eval time = 800.00 ms / 64 tokens",
		"total time = 900.00 ms / 86 tokens",
		"prompt eval time = 110.00 ms / 22 tokens",
		"eval time = 820.00 ms / 64 tokens",
		"total time = 930.00 ms / 86 tokens",
	}, "\n")

	timing := parseBenchmarkServerTimingLog(content)
	if timing.Count != 2 {
		t.Fatalf("count = %d", timing.Count)
	}
	if timing.PP != 210*time.Millisecond {
		t.Fatalf("pp = %v", timing.PP)
	}
	if timing.TG != 1620*time.Millisecond {
		t.Fatalf("tg = %v", timing.TG)
	}
	if timing.Total != 1830*time.Millisecond {
		t.Fatalf("total = %v", timing.Total)
	}
}

func TestApplyBenchmarkServerTimingOverridesClientEstimate(t *testing.T) {
	t.Parallel()

	startedAt := time.Date(2026, 4, 18, 19, 2, 47, 0, time.UTC)
	result := benchmarkMeasurement{
		StartedAt:        startedAt,
		FinishedAt:       startedAt.Add(980 * time.Millisecond),
		ColdStart:        980 * time.Millisecond,
		PPDuration:       980 * time.Millisecond,
		TGDuration:       980 * time.Millisecond,
		Total:            980 * time.Millisecond,
		CompletionTokens: 64,
		TokensPerSecond:  65.4,
	}
	overridden := applyBenchmarkServerTiming(result, benchmarkServerTiming{
		PP:    101*time.Millisecond + 530*time.Microsecond,
		TG:    861*time.Millisecond + 520*time.Microsecond,
		Total: 963*time.Millisecond + 50*time.Microsecond,
		Count: 1,
	})
	if overridden.PPDuration != 101*time.Millisecond+530*time.Microsecond {
		t.Fatalf("pp = %v", overridden.PPDuration)
	}
	if overridden.TGDuration != 861*time.Millisecond+520*time.Microsecond {
		t.Fatalf("tg = %v", overridden.TGDuration)
	}
	if overridden.Total != 963*time.Millisecond+50*time.Microsecond {
		t.Fatalf("total = %v", overridden.Total)
	}
	if overridden.ColdStart != overridden.PPDuration {
		t.Fatalf("cold start = %v pp = %v", overridden.ColdStart, overridden.PPDuration)
	}
	if overridden.TokensPerSecond <= 74 || overridden.TokensPerSecond >= 75 {
		t.Fatalf("tps = %f", overridden.TokensPerSecond)
	}
	if overridden.FinishedAt != startedAt.Add(963*time.Millisecond+50*time.Microsecond) {
		t.Fatalf("finished at = %v", overridden.FinishedAt)
	}
}

func TestWaitForBenchmarkServerTimingReadsNewLogChunk(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	path := filepath.Join(dir, "instance.log")
	initial := "old line\n"
	if err := os.WriteFile(path, []byte(initial), 0o644); err != nil {
		t.Fatalf("write initial log: %v", err)
	}
	offset := int64(len(initial))
	go func() {
		time.Sleep(50 * time.Millisecond)
		file, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return
		}
		defer file.Close()
		_, _ = file.WriteString("prompt eval time = 100.00 ms / 22 tokens\n")
		_, _ = file.WriteString("eval time = 800.00 ms / 64 tokens\n")
		_, _ = file.WriteString("total time = 900.00 ms / 86 tokens\n")
	}()

	timing := waitForBenchmarkServerTiming(path, offset, time.Second)
	if timing.Count != 1 {
		t.Fatalf("count = %d", timing.Count)
	}
	if timing.PP != 100*time.Millisecond || timing.TG != 800*time.Millisecond || timing.Total != 900*time.Millisecond {
		t.Fatalf("timing = %+v", timing)
	}
}
