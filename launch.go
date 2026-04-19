package main

import (
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
)

type LaunchSpec struct {
	ModelPath      string `json:"model_path"`
	BackendModelID string `json:"backend_model_id,omitempty"`
	LaunchMode     string `json:"launch_mode"`
	Host           string `json:"host"`
	Port           string `json:"port"`
	NGL            string `json:"ngl"`
	Parallel       string `json:"parallel"`
	BatchSize      string `json:"batch_size"`
	UBatchSize     string `json:"ubatch_size"`
	Threads        string `json:"threads"`
	ThreadsBatch   string `json:"threads_batch"`
	CacheTypeK     string `json:"cache_type_k"`
	CacheTypeV     string `json:"cache_type_v"`
	CtxSize        int    `json:"ctx_size"`
	OverflowMode   string `json:"overflow_mode"`
	StopSequence   string `json:"stop_sequence"`
	Temperature    string `json:"temperature"`
	TopK           string `json:"top_k"`
	TopP           string `json:"top_p"`
	RepeatPenalty  string `json:"repeat_penalty"`
	MMProjPath     string `json:"mmproj_path"`
	ChatTemplate   string `json:"chat_template"`
	SWAFull        bool   `json:"swa_full"`
	FlashAttn      bool   `json:"flash_attn"`
}

func (s LaunchSpec) commandArgs() []string {
	args := []string{
		"--model", s.ModelPath,
		"--host", s.Host,
		"--port", s.Port,
		"-ngl", s.NGL,
		"-c", strconv.Itoa(s.CtxSize),
	}
	if s.Parallel != "" {
		args = append(args, "--parallel", s.Parallel)
	}
	if s.BatchSize != "" {
		args = append(args, "--batch-size", s.BatchSize)
	}
	if s.UBatchSize != "" {
		args = append(args, "--ubatch-size", s.UBatchSize)
	}
	if s.Threads != "" {
		args = append(args, "--threads", s.Threads)
	}
	if s.ThreadsBatch != "" {
		args = append(args, "--threads-batch", s.ThreadsBatch)
	}
	if s.CacheTypeK != "" {
		args = append(args, "--cache-type-k", s.CacheTypeK)
	}
	if s.CacheTypeV != "" {
		args = append(args, "--cache-type-v", s.CacheTypeV)
	}
	if s.Temperature != "" {
		args = append(args, "--temp", s.Temperature)
	}
	if s.TopK != "" {
		args = append(args, "--top-k", s.TopK)
	}
	if s.TopP != "" {
		args = append(args, "--top-p", s.TopP)
	}
	if s.RepeatPenalty != "" {
		args = append(args, "--repeat-penalty", s.RepeatPenalty)
	}
	if s.OverflowMode == "reject" {
		args = append(args, "--no-context-shift")
	} else {
		args = append(args, "--context-shift")
	}
	if s.MMProjPath != "" {
		args = append(args, "--mmproj", s.MMProjPath)
	}
	if s.ChatTemplate != "" {
		args = append(args, "--chat-template", s.ChatTemplate)
	}
	if s.SWAFull {
		args = append(args, "--swa-full")
	}
	if s.FlashAttn {
		args = append(args, "--flash-attn", "on")
	}
	return args
}

var allowedCacheTypes = map[string]float64{
	"f32":    4,
	"f16":    2,
	"bf16":   2,
	"q8_0":   1,
	"q5_0":   0.625,
	"q5_1":   0.625,
	"q4_0":   0.5,
	"q4_1":   0.5,
	"iq4_nl": 0.5,
}

func validateCacheTypeField(label, value string) error {
	if normalizedAutoValue(value) {
		return nil
	}
	trimmed := strings.TrimSpace(strings.ToLower(value))
	if _, ok := allowedCacheTypes[trimmed]; !ok {
		return fmt.Errorf("%s不支持该类型", label)
	}
	return nil
}

func resolveCacheType(value string) string {
	if normalizedAutoValue(value) {
		return "f16"
	}
	return strings.TrimSpace(strings.ToLower(value))
}

func normalizeCacheTypeSelection(value string) string {
	resolved := resolveCacheType(value)
	if _, ok := allowedCacheTypes[resolved]; ok {
		return resolved
	}
	return "f16"
}

func cacheTypeBytesPerElement(cacheType string) float64 {
	if bytes, ok := allowedCacheTypes[cacheType]; ok {
		return bytes
	}
	return 2
}

func detectSystemMemoryBytes() uint64 {
	switch runtime.GOOS {
	case "darwin":
		out, err := exec.Command("sysctl", "-n", "hw.memsize").Output()
		if err == nil {
			if value, err := strconv.ParseUint(strings.TrimSpace(string(out)), 10, 64); err == nil {
				return value
			}
		}
	case "linux":
		data, err := os.ReadFile("/proc/meminfo")
		if err == nil {
			for _, line := range strings.Split(string(data), "\n") {
				if strings.HasPrefix(line, "MemTotal:") {
					fields := strings.Fields(line)
					if len(fields) >= 2 {
						if kb, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
							return kb * 1024
						}
					}
				}
			}
		}
	}
	return 0
}

func humanMemoryGiB(bytes uint64) float64 {
	if bytes == 0 {
		return 0
	}
	return float64(bytes) / float64(1<<30)
}

func normalizedAutoValue(value string) bool {
	trimmed := strings.TrimSpace(strings.ToLower(value))
	return trimmed == "" || trimmed == "auto"
}

func autoRecommendedNGL(meta modelMetadata, ctx int, totalMemoryBytes uint64) int {
	sizeGB := float64(meta.FileSizeBytes) / float64(1<<30)
	memGB := humanMemoryGiB(totalMemoryBytes)
	if sizeGB <= 0 {
		return 99
	}
	if memGB == 0 {
		memGB = 64
	}

	if memGB >= 96 {
		switch {
		case sizeGB <= 16 && ctx <= 65536:
			return 99
		case sizeGB <= 24 && ctx <= 32768:
			return 99
		case sizeGB <= 24 && ctx <= 65536:
			return 80
		case sizeGB <= 30 && ctx <= 32768:
			return 80
		case sizeGB <= 30 && ctx <= 65536:
			return 60
		case ctx >= 131072:
			return 40
		default:
			return 50
		}
	}

	if memGB >= 48 {
		switch {
		case sizeGB <= 8 && ctx <= 32768:
			return 99
		case sizeGB <= 16 && ctx <= 32768:
			return 80
		case ctx >= 65536:
			return 20
		default:
			return 40
		}
	}

	if sizeGB <= 8 && ctx <= 16384 {
		return 60
	}
	if ctx >= 65536 {
		return 0
	}
	return 20
}

func autoRecommendedParallel(meta modelMetadata, ctx int) int {
	sizeGB := float64(meta.FileSizeBytes) / float64(1<<30)
	switch {
	case sizeGB >= 20 || ctx >= 65536:
		return 1
	case sizeGB >= 10 || ctx >= 32768:
		return 2
	default:
		return 4
	}
}

func autoRecommendedBatchSize(ctx int) int {
	switch {
	case ctx <= 0:
		return 512
	case ctx <= 512:
		return ctx
	case ctx <= 2048:
		return ctx
	default:
		return 2048
	}
}

func autoRecommendedUBatchSize(batchSize int) int {
	if batchSize <= 0 {
		return 512
	}
	if batchSize < 512 {
		return batchSize
	}
	return 512
}

func autoRecommendedThreads(totalCPUs int, resolvedNGL int) int {
	if totalCPUs <= 1 {
		return 1
	}
	reserve := 4
	if resolvedNGL <= 0 {
		reserve = 2
	}
	threads := totalCPUs - reserve
	if threads < 4 {
		threads = totalCPUs
	}
	if threads > 12 {
		threads = 12
	}
	if threads < 1 {
		threads = 1
	}
	return threads
}

func autoRecommendedThreadsBatch(threads int) int {
	if threads > 12 {
		return 12
	}
	if threads < 1 {
		return 1
	}
	return threads
}

func (m *model) resolvedCacheTypeK() string {
	if normalizedAutoValue(m.inputs.cacheTypeK.Value()) {
		if recommendation, ok := m.currentAutoValueRecommendation(); ok {
			return normalizeCacheTypeSelection(recommendation.Candidate.CacheTypeK)
		}
	}
	return resolveCacheType(m.inputs.cacheTypeK.Value())
}

func (m *model) resolvedCacheTypeV() string {
	if normalizedAutoValue(m.inputs.cacheTypeV.Value()) {
		if recommendation, ok := m.currentAutoValueRecommendation(); ok {
			return normalizeCacheTypeSelection(recommendation.Candidate.CacheTypeV)
		}
	}
	return resolveCacheType(m.inputs.cacheTypeV.Value())
}

func (m *model) recommendationSourceForCacheType(inputValue string) string {
	if !normalizedAutoValue(inputValue) {
		return "手动"
	}
	if _, ok := m.currentAutoValueRecommendation(); ok {
		return "历史推荐"
	}
	return "经验"
}

func (m *model) recommendationSourceForNumericAuto(inputValue string) string {
	if !normalizedAutoValue(inputValue) {
		return "手动"
	}
	if _, ok := m.currentAutoValueRecommendation(); ok {
		return "历史推荐"
	}
	return "经验"
}

func (m *model) estimatedKVCacheGiB() float64 {
	meta := m.metadata
	if meta.BlockCount <= 0 || meta.HeadCount <= 0 || meta.KeyLength <= 0 {
		return 0
	}
	parallel, err := strconv.Atoi(m.resolvedParallel())
	if err != nil || parallel < 1 {
		parallel = 1
	}
	kvHeads := meta.KVHeadCount
	if kvHeads <= 0 {
		kvHeads = meta.HeadCount
	}
	valueLength := meta.ValueLength
	if valueLength <= 0 {
		valueLength = meta.KeyLength
	}
	bytesK := cacheTypeBytesPerElement(m.resolvedCacheTypeK())
	bytesV := cacheTypeBytesPerElement(m.resolvedCacheTypeV())
	ctx := float64(m.currentCtxSize())
	layers := float64(meta.BlockCount)
	headKV := float64(kvHeads)
	kDim := float64(meta.KeyLength)
	vDim := float64(valueLength)
	kvBytes := layers * ctx * headKV * ((kDim * bytesK) + (vDim * bytesV)) * float64(parallel)
	return kvBytes / float64(1<<30)
}

func (m *model) estimatedMemoryGiB() (weightsGiB, kvGiB, totalGiB, budgetGiB float64) {
	weightsGiB = float64(m.metadata.FileSizeBytes) / float64(1<<30)
	kvGiB = m.estimatedKVCacheGiB()
	bufferFactor := 1.12
	totalGiB = (weightsGiB + kvGiB) * bufferFactor
	budgetGiB = humanMemoryGiB(m.systemMemoryBytes)
	if runtime.GOOS == "darwin" && budgetGiB > 0 {
		budgetGiB *= 0.75
	}
	return
}

func (m *model) resolvedNGL() string {
	value := m.inputs.ngl.Value()
	if !normalizedAutoValue(value) {
		return strings.TrimSpace(value)
	}
	if recommendation, ok := m.currentAutoValueRecommendation(); ok {
		if resolved := strings.TrimSpace(recommendation.Candidate.NGL); resolved != "" {
			return resolved
		}
	}
	ctx := m.currentCtxSize()
	ngl := autoRecommendedNGL(m.metadata, ctx, m.systemMemoryBytes)
	return strconv.Itoa(ngl)
}

func (m *model) resolvedParallel() string {
	value := m.inputs.parallel.Value()
	if !normalizedAutoValue(value) {
		return strings.TrimSpace(value)
	}
	if recommendation, ok := m.currentAutoValueRecommendation(); ok {
		if resolved := strings.TrimSpace(recommendation.Candidate.Parallel); resolved != "" {
			return resolved
		}
	}
	parallel := autoRecommendedParallel(m.metadata, m.currentCtxSize())
	return strconv.Itoa(parallel)
}

func (m *model) resolvedThreads() string {
	value := m.inputs.threads.Value()
	if !normalizedAutoValue(value) {
		return strings.TrimSpace(value)
	}
	resolvedNGL, _ := strconv.Atoi(m.resolvedNGL())
	threads := autoRecommendedThreads(runtime.NumCPU(), resolvedNGL)
	return strconv.Itoa(threads)
}

func (m *model) resolvedBatchSize() string {
	value := m.inputs.batchSize.Value()
	if !normalizedAutoValue(value) {
		return strings.TrimSpace(value)
	}
	if recommendation, ok := m.currentAutoValueRecommendation(); ok {
		if resolved := strings.TrimSpace(recommendation.Candidate.BatchSize); resolved != "" {
			return resolved
		}
	}
	return strconv.Itoa(autoRecommendedBatchSize(m.currentCtxSize()))
}

func (m *model) resolvedUBatchSize() string {
	value := m.inputs.ubatchSize.Value()
	batchSize, err := strconv.Atoi(strings.TrimSpace(m.resolvedBatchSize()))
	if err != nil || batchSize < 1 {
		batchSize = autoRecommendedBatchSize(m.currentCtxSize())
	}
	if !normalizedAutoValue(value) {
		parsed, err := strconv.Atoi(strings.TrimSpace(value))
		if err == nil && parsed > 0 {
			return strconv.Itoa(parsed)
		}
	}
	if recommendation, ok := m.currentAutoValueRecommendation(); ok {
		if resolved := strings.TrimSpace(recommendation.Candidate.UBatchSize); resolved != "" {
			return resolved
		}
	}
	return strconv.Itoa(autoRecommendedUBatchSize(batchSize))
}

func (m *model) resolvedThreadsBatch() string {
	value := m.inputs.threadsBatch.Value()
	if !normalizedAutoValue(value) {
		return strings.TrimSpace(value)
	}
	threads, _ := strconv.Atoi(m.resolvedThreads())
	return strconv.Itoa(autoRecommendedThreadsBatch(threads))
}

func (m *model) autoTuningSummary() string {
	parts := make([]string, 0, 6)
	parts = append(parts, "启动模式="+launchModeLabel(m.launchMode))
	if normalizeLaunchMode(m.launchMode) == launchModeMinimal {
		if mem := humanMemoryGiB(m.systemMemoryBytes); mem > 0 {
			parts = append(parts, fmt.Sprintf("本机内存≈%.0fGB", mem))
		}
		return strings.Join(parts, "  ")
	}
	if normalizedAutoValue(m.inputs.ngl.Value()) {
		parts = append(parts, fmt.Sprintf("GPU层自动=%s（%s）", m.resolvedNGL(), m.recommendationSourceForNumericAuto(m.inputs.ngl.Value())))
	}
	if normalizedAutoValue(m.inputs.parallel.Value()) {
		parts = append(parts, fmt.Sprintf("并发自动=%s（%s）", m.resolvedParallel(), m.recommendationSourceForNumericAuto(m.inputs.parallel.Value())))
	}
	if normalizedAutoValue(m.inputs.batchSize.Value()) {
		parts = append(parts, fmt.Sprintf("批处理大小自动=%s（%s）", m.resolvedBatchSize(), m.recommendationSourceForNumericAuto(m.inputs.batchSize.Value())))
	}
	if normalizedAutoValue(m.inputs.ubatchSize.Value()) {
		parts = append(parts, fmt.Sprintf("物理批处理自动=%s（%s）", m.resolvedUBatchSize(), m.recommendationSourceForNumericAuto(m.inputs.ubatchSize.Value())))
	}
	if normalizedAutoValue(m.inputs.threads.Value()) {
		parts = append(parts, "线程自动="+m.resolvedThreads())
	}
	if normalizedAutoValue(m.inputs.threadsBatch.Value()) {
		parts = append(parts, "批处理线程自动="+m.resolvedThreadsBatch())
	}
	if normalizedAutoValue(m.inputs.cacheTypeK.Value()) {
		parts = append(parts, fmt.Sprintf("Cache-K自动=%s（%s）", m.resolvedCacheTypeK(), m.recommendationSourceForCacheType(m.inputs.cacheTypeK.Value())))
	}
	if normalizedAutoValue(m.inputs.cacheTypeV.Value()) {
		parts = append(parts, fmt.Sprintf("Cache-V自动=%s（%s）", m.resolvedCacheTypeV(), m.recommendationSourceForCacheType(m.inputs.cacheTypeV.Value())))
	}
	if mem := humanMemoryGiB(m.systemMemoryBytes); mem > 0 {
		parts = append(parts, fmt.Sprintf("本机内存≈%.0fGB", mem))
	}
	return strings.Join(parts, "  ")
}

func (m *model) resolvedLaunchSpec() LaunchSpec {
	spec := LaunchSpec{
		ModelPath:     m.inputs.model.Value(),
		LaunchMode:    normalizeLaunchMode(m.launchMode),
		Host:          m.inputs.host.Value(),
		Port:          m.inputs.port.Value(),
		NGL:           m.resolvedNGL(),
		Parallel:      m.resolvedParallel(),
		BatchSize:     m.resolvedBatchSize(),
		UBatchSize:    m.resolvedUBatchSize(),
		Threads:       m.resolvedThreads(),
		ThreadsBatch:  m.resolvedThreadsBatch(),
		CacheTypeK:    m.resolvedCacheTypeK(),
		CacheTypeV:    m.resolvedCacheTypeV(),
		CtxSize:       ctxSizes[m.ctxIndex],
		OverflowMode:  m.overflowMode,
		StopSequence:  strings.TrimSpace(m.inputs.stopSequence.Value()),
		Temperature:   strings.TrimSpace(m.inputs.temperature.Value()),
		TopK:          strings.TrimSpace(m.inputs.topK.Value()),
		TopP:          strings.TrimSpace(m.inputs.topP.Value()),
		RepeatPenalty: strings.TrimSpace(m.inputs.repeatPenalty.Value()),
		MMProjPath:    m.currentMMProjPath,
		ChatTemplate:  m.metadata.ChatTemplate,
		SWAFull:       m.swaFull,
		FlashAttn:     m.flashAttn,
	}
	if normalizeLaunchMode(m.launchMode) == launchModeMinimal {
		spec.Parallel = ""
		spec.BatchSize = ""
		spec.UBatchSize = ""
		spec.Threads = ""
		spec.ThreadsBatch = ""
		spec.CacheTypeK = ""
		spec.CacheTypeV = ""
		spec.StopSequence = ""
		spec.Temperature = ""
		spec.TopK = ""
		spec.TopP = ""
		spec.RepeatPenalty = ""
		spec.ChatTemplate = ""
	}
	return spec
}
