package main

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

type runtimeValidation struct {
	MetalEnabled         bool
	MetalDeviceName      string
	FitSucceeded         bool
	ProjectedMiB         int
	FreeMiB              int
	RemainingMiB         int
	GPULayersOffloaded   int
	GPULayersTotal       int
	ContextShiftDisabled bool
	ClearIdleDisabled    bool
	PartialOffload       bool
	CPUFallbackDetected  bool
	StartupFailed        bool
	ValidationNotes      []string
	ValidationWarnings   []string
	ValidationErrors     []string
}

var (
	instancePrefixPattern  = regexp.MustCompile(`^\[实例#(\d+)`)
	projectedMemoryPattern = regexp.MustCompile(`projected to use\s+(\d+) MiB of device memory vs\.\s+(\d+) MiB of free device memory`)
	remainingMemoryPattern = regexp.MustCompile(`will leave\s+(\d+)\s+>=\s+\d+ MiB of free device memory`)
	offloadedLayersPattern = regexp.MustCompile(`offloaded\s+(\d+)/(\d+) layers to GPU`)
)

func parseInstanceIDFromPrefixedLog(line string) int {
	matches := instancePrefixPattern.FindStringSubmatch(strings.TrimSpace(line))
	if len(matches) != 2 {
		return 0
	}
	id, err := strconv.Atoi(matches[1])
	if err != nil {
		return 0
	}
	return id
}

func appendUnique(values []string, value string) []string {
	value = strings.TrimSpace(value)
	if value == "" {
		return values
	}
	for _, existing := range values {
		if existing == value {
			return values
		}
	}
	return append(values, value)
}

func parseRuntimeValidationLine(line string, v *runtimeValidation) {
	line = strings.TrimSpace(line)
	if line == "" || v == nil {
		return
	}
	if idx := strings.Index(line, "ggml_metal_init: found device:"); idx >= 0 {
		v.MetalEnabled = true
		v.MetalDeviceName = strings.TrimSpace(strings.TrimPrefix(line[idx:], "ggml_metal_init: found device:"))
	}
	if strings.Contains(line, "llama_params_fit: successfully fit params to free device memory") {
		v.FitSucceeded = true
	}
	if matches := projectedMemoryPattern.FindStringSubmatch(line); len(matches) == 3 {
		v.ProjectedMiB, _ = strconv.Atoi(matches[1])
		v.FreeMiB, _ = strconv.Atoi(matches[2])
	}
	if matches := remainingMemoryPattern.FindStringSubmatch(line); len(matches) == 2 {
		v.RemainingMiB, _ = strconv.Atoi(matches[1])
	}
	if matches := offloadedLayersPattern.FindStringSubmatch(line); len(matches) == 3 {
		v.GPULayersOffloaded, _ = strconv.Atoi(matches[1])
		v.GPULayersTotal, _ = strconv.Atoi(matches[2])
		v.PartialOffload = v.GPULayersOffloaded < v.GPULayersTotal
	}
	if strings.Contains(line, "KV cache shifting is not supported") {
		v.ContextShiftDisabled = true
		v.ValidationNotes = appendUnique(v.ValidationNotes, "当前 context shift 未生效")
	}
	if strings.Contains(line, "--clear-idle requires --kv-unified") {
		v.ClearIdleDisabled = true
		v.ValidationNotes = appendUnique(v.ValidationNotes, "当前 clear-idle 未生效")
	}
	if strings.Contains(line, "n_ctx_seq (") && strings.Contains(line, "< n_ctx_train (") {
		v.ValidationNotes = appendUnique(v.ValidationNotes, "当前上下文未用满模型原生容量")
	}
	if strings.Contains(strings.ToLower(line), "fallback") && strings.Contains(strings.ToLower(line), "cpu") {
		v.CPUFallbackDetected = true
		v.ValidationErrors = appendUnique(v.ValidationErrors, "检测到 CPU fallback")
	}
	if strings.Contains(strings.ToLower(line), "failed") {
		switch {
		case strings.Contains(strings.ToLower(line), "metal"):
			v.StartupFailed = true
			v.ValidationErrors = appendUnique(v.ValidationErrors, "Metal 初始化失败")
		case strings.Contains(strings.ToLower(line), "memory"), strings.Contains(strings.ToLower(line), "alloc"), strings.Contains(strings.ToLower(line), "fit"):
			v.StartupFailed = true
			v.ValidationErrors = appendUnique(v.ValidationErrors, "启动阶段出现内存或 fit 失败")
		}
	}
	if strings.Contains(line, "Health") && strings.Contains(strings.ToLower(line), "failed") {
		v.StartupFailed = true
	}
}

func (m *model) applyRuntimeValidationFromLogLine(line string) {
	instanceID := parseInstanceIDFromPrefixedLog(line)
	if instanceID == 0 {
		return
	}
	m.updateInstance(instanceID, func(inst *managedInstance) {
		parseRuntimeValidationLine(line, &inst.Validation)
	})
}

func markInstanceStartupFailed(inst *managedInstance, reason string) {
	if inst == nil {
		return
	}
	inst.Validation.StartupFailed = true
	inst.Validation.ValidationErrors = appendUnique(inst.Validation.ValidationErrors, reason)
}

func formatRuntimeValidationSummary(v runtimeValidation) string {
	parts := make([]string, 0, 4)
	if v.MetalEnabled {
		parts = append(parts, fmt.Sprintf("Metal=%s", v.MetalDeviceName))
	}
	if v.ProjectedMiB > 0 && v.FreeMiB > 0 {
		parts = append(parts, fmt.Sprintf("fit=%d/%dMiB", v.ProjectedMiB, v.FreeMiB))
	}
	if v.GPULayersTotal > 0 {
		parts = append(parts, fmt.Sprintf("gpu=%d/%d", v.GPULayersOffloaded, v.GPULayersTotal))
	}
	return strings.Join(parts, " ")
}
