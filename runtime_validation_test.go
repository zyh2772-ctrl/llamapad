package main

import (
	"strings"
	"testing"
)

func TestParseRuntimeValidationLineCapturesSuccessSignals(t *testing.T) {
	t.Parallel()

	v := runtimeValidation{}
	lines := []string{
		"[实例#1 Model:11435] ggml_metal_init: found device: Apple M4 Max",
		"[实例#1 Model:11435] llama_params_fit_impl: projected to use 30652 MiB of device memory vs. 110037 MiB of free device memory",
		"[实例#1 Model:11435] llama_params_fit_impl: will leave 79384 >= 1024 MiB of free device memory",
		"[实例#1 Model:11435] llama_params_fit: successfully fit params to free device memory",
		"[实例#1 Model:11435] load_tensors: offloaded 41/41 layers to GPU",
		"[实例#1 Model:11435] common_init_from_params: KV cache shifting is not supported for this context, disabling KV cache shifting",
		"[实例#1 Model:11435] srv          init: init: --clear-idle requires --kv-unified, disabling",
		"[实例#1 Model:11435] llama_context: n_ctx_seq (65536) < n_ctx_train (262144) -- the full capacity of the model will not be utilized",
	}
	for _, line := range lines {
		parseRuntimeValidationLine(line, &v)
	}
	if !v.MetalEnabled || v.MetalDeviceName != "Apple M4 Max" {
		t.Fatalf("metal = %+v", v)
	}
	if !v.FitSucceeded || v.ProjectedMiB != 30652 || v.FreeMiB != 110037 || v.RemainingMiB != 79384 {
		t.Fatalf("fit = %+v", v)
	}
	if v.GPULayersOffloaded != 41 || v.GPULayersTotal != 41 || v.PartialOffload {
		t.Fatalf("gpu = %+v", v)
	}
	if !v.ContextShiftDisabled || !v.ClearIdleDisabled {
		t.Fatalf("flags = %+v", v)
	}
	if len(v.ValidationNotes) < 2 {
		t.Fatalf("notes = %+v", v.ValidationNotes)
	}
}

func TestParseInstanceIDFromPrefixedLog(t *testing.T) {
	t.Parallel()

	if got := parseInstanceIDFromPrefixedLog("[实例#12 Demo:11435] hello"); got != 12 {
		t.Fatalf("id = %d", got)
	}
	if got := parseInstanceIDFromPrefixedLog("no instance prefix"); got != 0 {
		t.Fatalf("id = %d", got)
	}
}

func TestEffectiveRiskWarningsPrefersValidatedSuccess(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.metadata = modelMetadata{FileSizeBytes: int64(28.5 * float64(1<<30)), QuantLabel: "F16"}
	m.ctxIndex = 5 // 65536
	m.inputs.ngl.SetValue("60")
	m.instances = []managedInstance{{
		ID:          1,
		DisplayName: "Model A",
		Validation: runtimeValidation{
			MetalEnabled:       true,
			MetalDeviceName:    "Apple M4 Max",
			FitSucceeded:       true,
			ProjectedMiB:       30652,
			FreeMiB:            110037,
			RemainingMiB:       79384,
			GPULayersOffloaded: 41,
			GPULayersTotal:     41,
		},
	}}
	m.selectedInstance = 0

	warnings := m.effectiveRiskWarnings()
	joined := stringsJoin(warnings)
	if containsSubstring(warnings, "预估注意：28.5 GB 大模型配合 64k ctx") {
		t.Fatalf("unexpected predicted warning: %v", warnings)
	}
	for _, want := range []string{"已验证：Metal 路径正常（Apple M4 Max）", "已验证：参数成功 fit 到设备内存", "已验证：41/41 层成功上 GPU"} {
		if !containsSubstring(warnings, want) {
			t.Fatalf("warnings %q missing %q", joined, want)
		}
	}
}

func TestApplyRuntimeValidationFromLogLineUpdatesSelectedInstance(t *testing.T) {
	t.Parallel()

	m := initialModel()
	m.instances = []managedInstance{{ID: 1, DisplayName: "Model A"}}
	m.applyRuntimeValidationFromLogLine("[实例#1 Model A:11435] load_tensors: offloaded 41/41 layers to GPU")
	if m.instances[0].Validation.GPULayersOffloaded != 41 || m.instances[0].Validation.GPULayersTotal != 41 {
		t.Fatalf("validation = %+v", m.instances[0].Validation)
	}
}

func containsSubstring(values []string, want string) bool {
	for _, value := range values {
		if strings.Contains(value, want) {
			return true
		}
	}
	return false
}

func stringsJoin(values []string) string {
	result := ""
	for i, value := range values {
		if i > 0 {
			result += " | "
		}
		result += value
	}
	return result
}
