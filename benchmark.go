package main

import (
	"bufio"
	"bytes"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

type benchmarkResultMsg struct {
	instanceID int
	status     string
	lines      []string
	result     benchmarkMeasurement
	err        error
}

type benchmarkRunConfig struct {
	ModelPath      string
	BackendModelID string
	Host           string
	Port           string
	TemplateKey    string
	TemplateName   string
	CtxSize        int
	NGL            string
	Parallel       string
	BatchSize      string
	UBatchSize     string
	Threads        string
	ThreadsBatch   string
	CacheTypeK     string
	CacheTypeV     string
	FlashAttn      bool
}

type benchmarkMeasurement struct {
	StartedAt        time.Time
	FinishedAt       time.Time
	TemplateKey      string
	TemplateName     string
	ColdStart        time.Duration
	PPDuration       time.Duration
	TGDuration       time.Duration
	Total            time.Duration
	CompletionTokens int
	TokensPerSecond  float64
	Config           benchmarkRunConfig
}

type benchmarkServerTiming struct {
	PP    time.Duration
	TG    time.Duration
	Total time.Duration
	Count int
}

type benchmarkExportRecord struct {
	InstanceID       int                `json:"instance_id"`
	DisplayName      string             `json:"display_name"`
	Status           string             `json:"status,omitempty"`
	Host             string             `json:"host"`
	Port             string             `json:"port"`
	StartedAt        time.Time          `json:"started_at"`
	FinishedAt       time.Time          `json:"finished_at"`
	ColdStartSeconds float64            `json:"cold_start_seconds"`
	PPSeconds        float64            `json:"pp_seconds"`
	TGSeconds        float64            `json:"tg_seconds"`
	TotalSeconds     float64            `json:"total_seconds"`
	CompletionTokens int                `json:"completion_tokens"`
	TokensPerSecond  float64            `json:"tokens_per_second"`
	Config           benchmarkRunConfig `json:"config"`
	ConfigSummary    string             `json:"config_summary"`
	PrimaryModelID   string             `json:"primary_model_id"`
	ExportedAt       time.Time          `json:"exported_at"`
}

type benchmarkPreset struct {
	Key         string
	Name        string
	Description string
	Prompt      string
	MaxTokens   int
	Concurrency int
}

var benchmarkPresets = []benchmarkPreset{
	{
		Key:         "single-best",
		Name:        "单请求最优",
		Description: "短提示词、单请求，适合看 PP 与单次生成速度。",
		Prompt:      "Please count from one to ten in a single short line.",
		MaxTokens:   64,
		Concurrency: 1,
	},
	{
		Key:         "long-context",
		Name:        "长上下文",
		Description: "长提示词压测，适合观察长上下文下的首 token 和生成速度。",
		Prompt:      strings.Repeat("Context chunk for long prompt benchmarking. ", 512) + "Summarize the repeated context in one concise sentence.",
		MaxTokens:   96,
		Concurrency: 1,
	},
	{
		Key:         "multi-concurrency",
		Name:        "多并发",
		Description: "并发请求压测，适合看吞吐与并发下的整体表现。",
		Prompt:      "Answer with a short numbered list from one to five.",
		MaxTokens:   64,
		Concurrency: 4,
	},
	{
		Key:         "kv-cache-compare",
		Name:        "KV cache 对比",
		Description: "长提示词 + 中等输出，适合在不同 Cache-K/V 配置实例之间批量比较。",
		Prompt:      strings.Repeat("KV cache sensitivity benchmark context. ", 384) + "Continue with a short technical summary.",
		MaxTokens:   80,
		Concurrency: 1,
	},
}

func benchmarkPresetAt(index int) benchmarkPreset {
	if len(benchmarkPresets) == 0 {
		return benchmarkPreset{}
	}
	if index < 0 {
		return benchmarkPresets[0]
	}
	if index >= len(benchmarkPresets) {
		return benchmarkPresets[len(benchmarkPresets)-1]
	}
	return benchmarkPresets[index]
}

func cycleBenchmarkPresetIndex(current, step int) int {
	if len(benchmarkPresets) == 0 {
		return 0
	}
	idx := current
	if idx < 0 || idx >= len(benchmarkPresets) {
		idx = 0
	}
	return (idx + step + len(benchmarkPresets)) % len(benchmarkPresets)
}

func benchmarkConfigFromInstance(inst managedInstance) benchmarkRunConfig {
	return benchmarkRunConfig{
		ModelPath:      inst.ModelPath,
		BackendModelID: inst.BackendModelID,
		Host:           inst.Host,
		Port:           inst.Port,
		CtxSize:        inst.Spec.CtxSize,
		NGL:            strings.TrimSpace(inst.Spec.NGL),
		Parallel:       strings.TrimSpace(inst.Spec.Parallel),
		BatchSize:      strings.TrimSpace(inst.Spec.BatchSize),
		UBatchSize:     strings.TrimSpace(inst.Spec.UBatchSize),
		Threads:        strings.TrimSpace(inst.Spec.Threads),
		ThreadsBatch:   strings.TrimSpace(inst.Spec.ThreadsBatch),
		CacheTypeK:     strings.TrimSpace(inst.Spec.CacheTypeK),
		CacheTypeV:     strings.TrimSpace(inst.Spec.CacheTypeV),
		FlashAttn:      inst.Spec.FlashAttn,
	}
}

func (c benchmarkRunConfig) summary() string {
	flashAttn := "off"
	if c.FlashAttn {
		flashAttn = "on"
	}
	parts := []string{
		fmt.Sprintf("template=%s", fallbackBenchmarkValue(c.TemplateName)),
		fmt.Sprintf("ctx=%d", c.CtxSize),
		fmt.Sprintf("ngl=%s", fallbackBenchmarkValue(c.NGL)),
		fmt.Sprintf("parallel=%s", fallbackBenchmarkValue(c.Parallel)),
		fmt.Sprintf("batch=%s", fallbackBenchmarkValue(c.BatchSize)),
		fmt.Sprintf("ubatch=%s", fallbackBenchmarkValue(c.UBatchSize)),
		fmt.Sprintf("threads=%s", fallbackBenchmarkValue(c.Threads)),
		fmt.Sprintf("threads-batch=%s", fallbackBenchmarkValue(c.ThreadsBatch)),
		fmt.Sprintf("cache-k=%s", fallbackBenchmarkValue(c.CacheTypeK)),
		fmt.Sprintf("cache-v=%s", fallbackBenchmarkValue(c.CacheTypeV)),
		fmt.Sprintf("fa=%s", flashAttn),
	}
	return strings.Join(parts, " | ")
}

func fallbackBenchmarkValue(value string) string {
	trimmed := strings.TrimSpace(value)
	if trimmed == "" {
		return "default"
	}
	return trimmed
}

func benchmarkLogOffset(path string) int64 {
	if strings.TrimSpace(path) == "" {
		return 0
	}
	info, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return info.Size()
}

func parseBenchmarkServerTimingLog(content string) benchmarkServerTiming {
	var timing benchmarkServerTiming
	scanner := bufio.NewScanner(strings.NewReader(content))
	var currentPP time.Duration
	var currentTG time.Duration
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		line = benchmarkTimingPayload(line)
		switch {
		case strings.HasPrefix(line, "prompt eval time ="):
			currentPP = parseTimingLineMilliseconds(line)
		case strings.HasPrefix(line, "eval time ="):
			currentTG = parseTimingLineMilliseconds(line)
		case strings.HasPrefix(line, "total time ="):
			currentTotal := parseTimingLineMilliseconds(line)
			if currentPP > 0 && currentTG > 0 && currentTotal > 0 {
				timing.PP += currentPP
				timing.TG += currentTG
				timing.Total += currentTotal
				timing.Count++
			}
			currentPP = 0
			currentTG = 0
		}
	}
	return timing
}

func benchmarkTimingPayload(line string) string {
	line = strings.TrimSpace(line)
	for _, marker := range []string{"prompt eval time =", "eval time =", "total time ="} {
		if idx := strings.Index(line, marker); idx >= 0 {
			return line[idx:]
		}
	}
	return line
}

func parseTimingLineMilliseconds(line string) time.Duration {
	const marker = "="
	idx := strings.Index(line, marker)
	if idx < 0 {
		return 0
	}
	rest := strings.TrimSpace(line[idx+1:])
	msIdx := strings.Index(rest, " ms")
	if msIdx < 0 {
		return 0
	}
	return parseMilliseconds(rest[:msIdx])
}

func parseMilliseconds(raw string) time.Duration {
	parsed, err := strconv.ParseFloat(strings.TrimSpace(raw), 64)
	if err != nil || parsed <= 0 {
		return 0
	}
	return time.Duration(parsed * float64(time.Millisecond))
}

func waitForBenchmarkServerTiming(logPath string, offset int64, timeout time.Duration) benchmarkServerTiming {
	if strings.TrimSpace(logPath) == "" {
		return benchmarkServerTiming{}
	}
	deadline := time.Now().Add(timeout)
	var last benchmarkServerTiming
	for time.Now().Before(deadline) {
		content, err := readLogChunk(logPath, offset)
		if err == nil {
			last = parseBenchmarkServerTimingLog(content)
			if last.Count > 0 {
				return last
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	return last
}

func readLogChunk(path string, offset int64) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	if offset > 0 {
		if _, err := file.Seek(offset, io.SeekStart); err != nil {
			return "", err
		}
	}
	content, err := io.ReadAll(file)
	if err != nil {
		return "", err
	}
	return string(content), nil
}

func applyBenchmarkServerTiming(result benchmarkMeasurement, timing benchmarkServerTiming) benchmarkMeasurement {
	if timing.Count == 0 || timing.PP <= 0 || timing.TG <= 0 || timing.Total <= 0 {
		return result
	}
	result.PPDuration = timing.PP
	result.TGDuration = timing.TG
	result.Total = timing.Total
	result.ColdStart = timing.PP
	result.FinishedAt = result.StartedAt.Add(timing.Total)
	if result.CompletionTokens > 0 {
		result.TokensPerSecond = float64(result.CompletionTokens) / timing.TG.Seconds()
	}
	return result
}

func benchmarkExportDirPath() string {
	return filepath.Join(configRootPath(), "benchmarks")
}

func benchmarkExportBaseName(now time.Time) string {
	return fmt.Sprintf("benchmark-%s", now.Format("20060102-150405"))
}

func benchmarkResultsForExport(results map[int]benchmarkMeasurement, instances []managedInstance, now time.Time) []benchmarkExportRecord {
	records := make([]benchmarkExportRecord, 0, len(results))
	for _, inst := range instances {
		result, ok := results[inst.ID]
		if !ok {
			continue
		}
		records = append(records, benchmarkExportRecord{
			InstanceID:       inst.ID,
			DisplayName:      inst.DisplayName,
			Status:           inst.Benchmark,
			Host:             inst.Host,
			Port:             inst.Port,
			StartedAt:        result.StartedAt,
			FinishedAt:       result.FinishedAt,
			ColdStartSeconds: result.ColdStart.Seconds(),
			PPSeconds:        result.PPDuration.Seconds(),
			TGSeconds:        result.TGDuration.Seconds(),
			TotalSeconds:     result.Total.Seconds(),
			CompletionTokens: result.CompletionTokens,
			TokensPerSecond:  result.TokensPerSecond,
			Config:           result.Config,
			ConfigSummary:    result.Config.summary(),
			PrimaryModelID:   inst.apiModelID(),
			ExportedAt:       now,
		})
	}
	sort.Slice(records, func(i, j int) bool {
		if records[i].TokensPerSecond == records[j].TokensPerSecond {
			return records[i].InstanceID < records[j].InstanceID
		}
		return records[i].TokensPerSecond > records[j].TokensPerSecond
	})
	return records
}

func exportBenchmarkResults(results map[int]benchmarkMeasurement, instances []managedInstance, now time.Time) (string, string, error) {
	records := benchmarkResultsForExport(results, instances, now)
	if len(records) == 0 {
		return "", "", nil
	}
	dirPath := benchmarkExportDirPath()
	if err := os.MkdirAll(dirPath, 0o755); err != nil {
		return "", "", err
	}
	baseName := benchmarkExportBaseName(now)
	jsonPath := filepath.Join(dirPath, baseName+".json")
	csvPath := filepath.Join(dirPath, baseName+".csv")
	jsonPayload, err := json.MarshalIndent(records, "", "  ")
	if err != nil {
		return "", "", err
	}
	if err := os.WriteFile(jsonPath, append(jsonPayload, '\n'), 0o644); err != nil {
		return "", "", err
	}
	if err := writeBenchmarkCSV(csvPath, records); err != nil {
		return "", "", err
	}
	return jsonPath, csvPath, nil
}

func writeBenchmarkCSV(path string, records []benchmarkExportRecord) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()
	writer := csv.NewWriter(file)
	defer writer.Flush()
	headers := []string{"rank", "instance_id", "display_name", "status", "host", "port", "model_id", "started_at", "finished_at", "cold_start_seconds", "pp_seconds", "tg_seconds", "total_seconds", "completion_tokens", "tokens_per_second", "ctx_size", "ngl", "parallel", "batch_size", "ubatch_size", "threads", "threads_batch", "cache_type_k", "cache_type_v", "flash_attn", "config_summary"}
	if err := writer.Write(headers); err != nil {
		return err
	}
	for idx, record := range records {
		row := []string{
			strconv.Itoa(idx + 1),
			strconv.Itoa(record.InstanceID),
			record.DisplayName,
			record.Status,
			record.Host,
			record.Port,
			record.PrimaryModelID,
			record.StartedAt.Format(time.RFC3339),
			record.FinishedAt.Format(time.RFC3339),
			fmt.Sprintf("%.6f", record.ColdStartSeconds),
			fmt.Sprintf("%.6f", record.PPSeconds),
			fmt.Sprintf("%.6f", record.TGSeconds),
			fmt.Sprintf("%.6f", record.TotalSeconds),
			strconv.Itoa(record.CompletionTokens),
			fmt.Sprintf("%.6f", record.TokensPerSecond),
			strconv.Itoa(record.Config.CtxSize),
			fallbackBenchmarkValue(record.Config.NGL),
			fallbackBenchmarkValue(record.Config.Parallel),
			fallbackBenchmarkValue(record.Config.BatchSize),
			fallbackBenchmarkValue(record.Config.UBatchSize),
			fallbackBenchmarkValue(record.Config.Threads),
			fallbackBenchmarkValue(record.Config.ThreadsBatch),
			fallbackBenchmarkValue(record.Config.CacheTypeK),
			fallbackBenchmarkValue(record.Config.CacheTypeV),
			strconv.FormatBool(record.Config.FlashAttn),
			record.ConfigSummary,
		}
		if err := writer.Write(row); err != nil {
			return err
		}
	}
	if err := writer.Error(); err != nil {
		return err
	}
	return nil
}

func benchmarkRequestBody(modelID string) []byte {
	return benchmarkRequestBodyForPreset(modelID, benchmarkPresetAt(0))
}

func benchmarkRequestBodyForPreset(modelID string, preset benchmarkPreset) []byte {
	prompt := strings.TrimSpace(preset.Prompt)
	if prompt == "" {
		prompt = "Please count from one to ten in a single short line."
	}
	maxTokens := preset.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 64
	}
	body := map[string]any{
		"model": modelID,
		"messages": []map[string]string{{
			"role":    "user",
			"content": prompt,
		}},
		"temperature": 0,
		"max_tokens":  maxTokens,
		"stream":      true,
		"stream_options": map[string]any{
			"include_usage": true,
		},
	}
	payload, _ := json.Marshal(body)
	return payload
}

func measureSingleTokensPerSecond(client *http.Client, baseURL, modelID string, preset benchmarkPreset) (benchmarkMeasurement, error) {
	payload := benchmarkRequestBodyForPreset(modelID, preset)
	start := time.Now()
	req, err := http.NewRequest(http.MethodPost, strings.TrimRight(baseURL, "/")+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return benchmarkMeasurement{}, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return benchmarkMeasurement{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return benchmarkMeasurement{}, fmt.Errorf("benchmark failed: %s %s", resp.Status, strings.TrimSpace(string(body)))
	}

	var firstTokenAt time.Time
	completionTokens := 0
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			break
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			continue
		}
		if firstTokenAt.IsZero() {
			for _, choice := range chunk.Choices {
				if choice.Delta.Content != "" {
					firstTokenAt = time.Now()
					break
				}
			}
		}
		if chunk.Usage != nil && chunk.Usage.CompletionTokens > 0 {
			completionTokens = chunk.Usage.CompletionTokens
		}
	}
	if err := scanner.Err(); err != nil {
		return benchmarkMeasurement{}, err
	}

	finishedAt := time.Now()
	total := finishedAt.Sub(start)
	coldStart := total
	ppDuration := total
	if !firstTokenAt.IsZero() {
		ppDuration = firstTokenAt.Sub(start)
		coldStart = ppDuration
	}
	tgDuration := total - ppDuration
	if tgDuration <= 0 {
		tgDuration = total
	}
	tps := 0.0
	if completionTokens > 0 && tgDuration > 0 {
		tps = float64(completionTokens) / tgDuration.Seconds()
	}

	return benchmarkMeasurement{
		StartedAt:        start,
		FinishedAt:       finishedAt,
		TemplateKey:      preset.Key,
		TemplateName:     preset.Name,
		ColdStart:        coldStart,
		PPDuration:       ppDuration,
		TGDuration:       tgDuration,
		Total:            total,
		CompletionTokens: completionTokens,
		TokensPerSecond:  tps,
	}, nil
}

func measureTokensPerSecond(client *http.Client, baseURL, modelID string) (benchmarkMeasurement, error) {
	return measureTokensPerSecondWithPreset(client, baseURL, modelID, benchmarkPresetAt(0))
}

func measureTokensPerSecondWithPreset(client *http.Client, baseURL, modelID string, preset benchmarkPreset) (benchmarkMeasurement, error) {
	if preset.Concurrency <= 1 {
		return measureSingleTokensPerSecond(client, baseURL, modelID, preset)
	}
	type benchmarkRun struct {
		result benchmarkMeasurement
		err    error
	}
	start := time.Now()
	resultCh := make(chan benchmarkRun, preset.Concurrency)
	for range preset.Concurrency {
		go func() {
			result, err := measureSingleTokensPerSecond(client, baseURL, modelID, preset)
			resultCh <- benchmarkRun{result: result, err: err}
		}()
	}
	results := make([]benchmarkMeasurement, 0, preset.Concurrency)
	for range preset.Concurrency {
		run := <-resultCh
		if run.err != nil {
			return benchmarkMeasurement{}, run.err
		}
		results = append(results, run.result)
	}
	finishedAt := time.Now()
	aggregated := benchmarkMeasurement{
		StartedAt:    start,
		FinishedAt:   finishedAt,
		TemplateKey:  preset.Key,
		TemplateName: preset.Name,
		Total:        finishedAt.Sub(start),
	}
	if len(results) == 0 {
		return aggregated, nil
	}
	var totalPP time.Duration
	var totalColdStart time.Duration
	var totalTG time.Duration
	var totalTokens int
	for _, result := range results {
		totalPP += result.PPDuration
		totalColdStart += result.ColdStart
		totalTG += result.TGDuration
		totalTokens += result.CompletionTokens
	}
	aggregated.ColdStart = totalColdStart / time.Duration(len(results))
	aggregated.PPDuration = totalPP / time.Duration(len(results))
	aggregated.TGDuration = totalTG / time.Duration(len(results))
	aggregated.CompletionTokens = totalTokens
	if aggregated.Total > 0 && totalTokens > 0 {
		aggregated.TokensPerSecond = float64(totalTokens) / aggregated.Total.Seconds()
	}
	return aggregated, nil
}

func formatBenchmarkStatus(result benchmarkMeasurement) string {
	if result.TokensPerSecond > 0 {
		return fmt.Sprintf("冷启动 %.2fs / PP %.2fs / TG %.2fs / %.1f tok/s", result.ColdStart.Seconds(), result.PPDuration.Seconds(), result.TGDuration.Seconds(), result.TokensPerSecond)
	}
	return fmt.Sprintf("冷启动 %.2fs / PP %.2fs / TG %.2fs / token数未知", result.ColdStart.Seconds(), result.PPDuration.Seconds(), result.TGDuration.Seconds())
}

func runBenchmarkCmd(inst managedInstance, preset benchmarkPreset) tea.Cmd {
	baseURL := healthCheckBaseURL(inst.Host, inst.Port)
	logOffset := benchmarkLogOffset(inst.LogPath)
	return func() tea.Msg {
		client := &http.Client{Timeout: 120 * time.Second}
		result, err := measureTokensPerSecondWithPreset(client, baseURL, inst.apiModelID(), preset)
		if err != nil {
			return benchmarkResultMsg{
				instanceID: inst.ID,
				status:     "测速失败",
				err:        err,
				lines: []string{
					fmt.Sprintf("实例#%d 测速失败：%s", inst.ID, err),
				},
			}
		}
		serverTiming := waitForBenchmarkServerTiming(inst.LogPath, logOffset, 2*time.Second)
		result = applyBenchmarkServerTiming(result, serverTiming)
		result.Config = benchmarkConfigFromInstance(inst)
		result.Config.TemplateKey = preset.Key
		result.Config.TemplateName = preset.Name
		status := formatBenchmarkStatus(result)
		lines := []string{
			fmt.Sprintf("实例#%d 测速完成（模板：%s）：%s", inst.ID, preset.Name, status),
			fmt.Sprintf("实例#%d 参数：%s", inst.ID, result.Config.summary()),
			fmt.Sprintf("实例#%d 冷启动：%.2fs，PP：%.2fs，TG：%.2fs，TPS：%.1f tok/s", inst.ID, result.ColdStart.Seconds(), result.PPDuration.Seconds(), result.TGDuration.Seconds(), result.TokensPerSecond),
			fmt.Sprintf("实例#%d 完成时间：%s", inst.ID, result.FinishedAt.Format(time.RFC3339)),
			fmt.Sprintf("实例#%d 总耗时：%.2fs，生成 token：%d", inst.ID, result.Total.Seconds(), result.CompletionTokens),
		}
		return benchmarkResultMsg{
			instanceID: inst.ID,
			status:     status,
			lines:      lines,
			result:     result,
		}
	}
}
